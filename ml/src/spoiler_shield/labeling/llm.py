"""Sentence-level spoiler labels for flagged IMDb reviews, from Claude (task P2.1).

The IMDb Spoiler Dataset only says whether a whole review contains a spoiler.
This module asks Claude which sentences of each flagged review are the
spoilers, giving it the film's plot synopsis so it can tell a real plot
reveal from an opinion. It runs through the Message Batches API, which costs
half the standard price, and asks for a fixed JSON reply (structured outputs).

Only films in the **train** and **validation** splits are labelled. Test films
are never sent, so the gold set and test metrics stay independent of the
labeller.

Flow: ``plan`` (choose reviews, estimate cost, no API calls) -> ``submit``
(create the batch) -> ``collect`` (read results into a labels file that
``prepare`` merges into the IMDb examples).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spoiler_shield.data.sources import imdb_review_id, imdb_review_sentences
from spoiler_shield.data.splits import split_of
from spoiler_shield.data.titles import load_imdb_titles, normalise_imdb_id

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"  # sentence classification; raise only if agreement is poor
MAX_TOKENS = 8000  # thinking counts toward this; replies themselves are short
MAX_SENTENCES = 60  # longer reviews are skipped rather than truncated

# Standard prices per million tokens (input, output); batches cost half.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# The labelling instructions live in a text file so they can be read and
# reviewed as prose. Changing them changes every label: bump the file and rerun.
GUIDELINE = (Path(__file__).with_name("guideline.txt")).read_text(encoding="utf-8").strip()

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "i": {"type": "integer"},
                    "spoiler": {"type": "boolean"},
                    "confident": {"type": "boolean"},
                },
                "required": ["i", "spoiler", "confident"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["labels"],
    "additionalProperties": False,
}


@dataclass
class ReviewJob:
    custom_id: str
    review_id: str
    movie_id: str
    title: str
    sentences: list[tuple[int, str]]  # (sentence index in review, text)
    params: dict[str, Any] = field(default_factory=dict)


def _rank(key: str) -> bytes:
    return hashlib.sha256(f"labeller-v1:{key}".encode()).digest()


def load_film_context(details_path: str | Path) -> dict[str, str]:
    """Plot synopsis per film, falling back to the short summary."""
    out: dict[str, str] = {}
    with Path(details_path).open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            text = (d.get("plot_synopsis") or "").strip() or (d.get("plot_summary") or "").strip()
            if text:
                out[normalise_imdb_id(d["movie_id"])] = text
    return out


def select_reviews(
    reviews_path: str | Path, *, n_reviews: int, per_film: int = 5
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Flagged reviews of non-test, titled films: at most ``per_film`` each, by hash."""
    titles = load_imdb_titles()
    by_film: dict[str, list[tuple[bytes, int, dict[str, Any]]]] = {}
    with Path(reviews_path).open(encoding="utf-8") as f:
        for n, line in enumerate(f):
            r = json.loads(line)
            if not r["is_spoiler"]:
                continue
            movie_id = normalise_imdb_id(str(r["movie_id"]))
            if movie_id not in titles or split_of(f"imdb:{movie_id}") == "test":
                continue
            by_film.setdefault(movie_id, []).append((_rank(str(n)), n, r))
    chosen: list[tuple[bytes, int, dict[str, Any]]] = []
    for reviews in by_film.values():
        chosen += sorted(reviews, key=lambda x: x[0])[:per_film]
    for _, n, r in sorted(chosen, key=lambda x: x[0])[:n_reviews]:
        yield n, r


def build_params(
    title: str,
    synopsis: str,
    sentences: list[tuple[int, str]],
    *,
    model: str,
    effort: str,
) -> dict[str, Any]:
    """One Messages request. Guideline and synopsis come first so they can be cached."""
    numbered = "\n".join(f"{k}. {text}" for k, (_, text) in enumerate(sentences))
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": GUIDELINE,
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
        },
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Title: {title}\n\nPlot synopsis:\n{synopsis}",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "text",
                        "text": "Review sentences, in order. Label every one, using its "
                        f"number as i:\n\n{numbered}",
                    },
                ],
            }
        ],
    }


def plan_jobs(
    reviews_path: str | Path,
    details_path: str | Path,
    *,
    n_reviews: int,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
) -> list[ReviewJob]:
    titles = load_imdb_titles()
    context = load_film_context(details_path)
    jobs: list[ReviewJob] = []
    for n, r in select_reviews(reviews_path, n_reviews=n_reviews):
        movie_id = normalise_imdb_id(str(r["movie_id"]))
        sentences = [(i, s) for i, s, _ in imdb_review_sentences(r["review_text"])]
        if not sentences or len(sentences) > MAX_SENTENCES or movie_id not in context:
            continue
        jobs.append(
            ReviewJob(
                custom_id=f"r{n}",  # API ids allow letters, digits, - and _ only
                review_id=imdb_review_id(r, n),
                movie_id=movie_id,
                title=titles[movie_id],
                sentences=sentences,
                params=build_params(
                    titles[movie_id], context[movie_id], sentences, model=model, effort=effort
                ),
            )
        )
    return jobs


@dataclass(frozen=True)
class CostEstimate:
    requests: int
    input_tokens: int
    output_tokens: int
    batch_cost_usd: dict[str, float]


def estimate_cost(jobs: list[ReviewJob], *, thinking_tokens_per_request: int = 300) -> CostEstimate:
    """Rough cost before any API call: about 4 characters per token, no cache discount.

    Output allows for the JSON reply plus some thinking; at low effort thinking
    is usually short. Treat this as an upper-end guide, not a quote.
    """
    chars_in = sum(
        len(GUIDELINE) + sum(len(b["text"]) for b in j.params["messages"][0]["content"])
        for j in jobs
    )
    tokens_in = chars_in // 4
    tokens_out = sum(15 * len(j.sentences) + thinking_tokens_per_request for j in jobs)
    cost = {
        m: round(0.5 * (tokens_in * p_in + tokens_out * p_out) / 1e6, 2)
        for m, (p_in, p_out) in PRICES.items()
    }
    return CostEstimate(len(jobs), tokens_in, tokens_out, cost)


def save_jobs(jobs: list[ReviewJob], path: str | Path) -> None:
    """Keep the id mapping so results can be matched back to sentences later."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for j in jobs:
            row = {"custom_id": j.custom_id, "review_id": j.review_id, "sentences": j.sentences}
            f.write(json.dumps(row) + "\n")


def load_jobs(path: str | Path) -> dict[str, dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return {row["custom_id"]: row for row in map(json.loads, f)}


def submit(client: Any, jobs: list[ReviewJob]) -> str:
    """Create the batch. Returns its id."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    requests = [
        Request(custom_id=j.custom_id, params=MessageCreateParamsNonStreaming(**j.params))
        for j in jobs
    ]
    return client.messages.batches.create(requests=requests).id


@dataclass
class CollectReport:
    labelled_reviews: int = 0
    labelled_sentences: int = 0
    spoiler_sentences: int = 0
    low_confidence: int = 0
    failed: dict[str, int] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0


def parse_labels(text: str, n_sentences: int) -> list[tuple[bool, bool]] | None:
    """Return (spoiler, confident) per sentence, or None if the reply is incomplete."""
    try:
        labels = json.loads(text)["labels"]
    except (ValueError, KeyError, TypeError):
        return None
    by_index = {
        x["i"]: (bool(x["spoiler"]), bool(x["confident"]))
        for x in labels
        if isinstance(x, dict) and isinstance(x.get("i"), int)
    }
    if set(by_index) != set(range(n_sentences)):
        return None
    return [by_index[k] for k in range(n_sentences)]


def collect(
    results: Iterable[Any], jobs: dict[str, dict[str, Any]], out_path: str | Path, model: str
) -> CollectReport:
    """Write one label row per sentence from batch results; count what failed and why."""
    report = CollectReport()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(out_path).open("w", encoding="utf-8") as out:
        for result in results:
            job = jobs.get(result.custom_id)
            kind = result.result.type
            if job is None or kind != "succeeded":
                reason = "unknown_id" if job is None else kind
                report.failed[reason] = report.failed.get(reason, 0) + 1
                continue
            msg = result.result.message
            usage = msg.usage
            report.input_tokens += (usage.input_tokens or 0) + (
                usage.cache_creation_input_tokens or 0
            )
            report.cache_read_tokens += usage.cache_read_input_tokens or 0
            report.output_tokens += usage.output_tokens or 0
            if msg.stop_reason != "end_turn":
                reason = msg.stop_reason or "no_stop_reason"
                report.failed[reason] = report.failed.get(reason, 0) + 1
                continue
            text = next((b.text for b in msg.content if b.type == "text"), "")
            parsed = parse_labels(text, len(job["sentences"]))
            if parsed is None:
                report.failed["incomplete_reply"] = report.failed.get("incomplete_reply", 0) + 1
                continue
            report.labelled_reviews += 1
            for (i, _), (spoiler, confident) in zip(job["sentences"], parsed, strict=True):
                row = {
                    "example_id": f"imdb:{job['review_id']}:{i}",
                    "label": int(spoiler),
                    "confident": confident,
                    "labeller": model,
                }
                out.write(json.dumps(row) + "\n")
                report.labelled_sentences += 1
                report.spoiler_sentences += int(spoiler)
                report.low_confidence += int(not confident)
    return report


def load_llm_labels(path: str | Path, *, confident_only: bool = True) -> dict[str, int]:
    """Example id to 0 or 1, for merging into the IMDb examples."""
    out: dict[str, int] = {}
    with Path(path).open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            if confident_only and not row["confident"]:
                continue
            out[row["example_id"]] = int(row["label"])
    return out
