"""Build gold-set candidates from held-out IMDb films (tracker task P1.7).

The gold set is the final exam, so it must come from films the model never
trains on. Candidates are drawn only from IMDb films in the **test** split.

Sampling is stratified, because spoilers are rare: most sentences come from
reviews their authors flagged as containing spoilers, the rest from unflagged
reviews. Each candidate records its stratum in a manifest, so metrics can be
reweighted to the natural spoiler rate later. Everything is chosen by hashing,
so the same inputs always give the same gold set.

Sentences are labelled by a person in the gold-set labelling page, with
Claude's pre-labels as suggestions and a blind audit on one sentence in four.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from spoiler_shield.data.cleaning import clean_sentence, is_usable
from spoiler_shield.data.segment import split_sentences
from spoiler_shield.data.splits import split_of
from spoiler_shield.data.titles import load_imdb_titles, normalise_imdb_id

Stratum = Literal["flagged", "unflagged"]
MAX_WORDS = 50
"""Very long sentences are rare in comments and slow to judge, so skip them."""
PER_REVIEW_CAP = 2
"""At most this many sentences from one review, so no single reviewer dominates."""


def _rank(key: str) -> bytes:
    return hashlib.sha256(f"gold-v1:{key}".encode()).digest()


@dataclass(frozen=True)
class Candidate:
    example_id: str
    title_id: str
    title: str
    sentence: str
    context: str
    review_id: str
    stratum: Stratum


def _review_sentences(
    movie_id: str, review_id: str, text: str, stratum: Stratum
) -> list[Candidate]:
    out: list[Candidate] = []
    previous = ""
    for i, raw in enumerate(split_sentences(text)):
        sentence = clean_sentence(raw)
        if not is_usable(sentence):
            continue
        if len(sentence.split()) <= MAX_WORDS:
            out.append(
                Candidate(
                    example_id=f"gold-imdb:{review_id}:{i}",
                    title_id=f"imdb:{movie_id}",
                    title="",
                    sentence=sentence,
                    context=previous,
                    review_id=review_id,
                    stratum=stratum,
                )
            )
        previous = sentence
    return out


def _pick(cands: list[Candidate], n: int) -> list[Candidate]:
    chosen: list[Candidate] = []
    per_review: dict[str, int] = defaultdict(int)
    for c in sorted(cands, key=lambda c: _rank(c.example_id)):
        if per_review[c.review_id] >= PER_REVIEW_CAP:
            continue
        chosen.append(c)
        per_review[c.review_id] += 1
        if len(chosen) == n:
            break
    return chosen


def build_gold_candidates(
    reviews_path: str | Path,
    *,
    n_films: int = 25,
    flagged_per_film: int = 14,
    unflagged_per_film: int = 6,
    min_reviews_each: int = 5,
    titles: dict[str, str] | None = None,
) -> dict[str, list[Candidate]]:
    """Return {title_id: candidates} for ``n_films`` held-out IMDb films."""
    titles = load_imdb_titles() if titles is None else titles
    reviews: dict[str, dict[Stratum, list[tuple[str, str]]]] = defaultdict(
        lambda: {"flagged": [], "unflagged": []}
    )
    with Path(reviews_path).open(encoding="utf-8") as f:
        for n, line in enumerate(f):
            r = json.loads(line)
            movie_id = normalise_imdb_id(str(r["movie_id"]))
            if movie_id not in titles or split_of(f"imdb:{movie_id}") != "test":
                continue
            stratum: Stratum = "flagged" if r["is_spoiler"] else "unflagged"
            review_id = f"{movie_id}:{r.get('user_id', 'anon')}:{n}"
            reviews[movie_id][stratum].append((review_id, r["review_text"]))

    eligible = [
        m
        for m, by in reviews.items()
        if len(by["flagged"]) >= min_reviews_each and len(by["unflagged"]) >= min_reviews_each
    ]
    films = sorted(eligible, key=lambda m: _rank(m))[:n_films]

    out: dict[str, list[Candidate]] = {}
    for movie_id in sorted(films, key=lambda m: titles[m]):
        picked: list[Candidate] = []
        quotas: tuple[tuple[Stratum, int], ...] = (
            ("flagged", flagged_per_film),
            ("unflagged", unflagged_per_film),
        )
        for stratum, n in quotas:
            pool = [
                c
                for review_id, text in reviews[movie_id][stratum]
                for c in _review_sentences(movie_id, review_id, text, stratum)
            ]
            picked += _pick(pool, n)
        title = titles[movie_id]
        out[f"imdb:{movie_id}"] = [Candidate(**{**c.__dict__, "title": title}) for c in picked]
    return out


def write_gold_outputs(
    films: dict[str, list[Candidate]], batches_dir: Path, manifest_path: Path
) -> tuple[int, int]:
    """Write one labelling-page batch per film plus a manifest of strata.

    Batch files are what the labelling page stores; the manifest maps each
    example id to its stratum for reweighting.
    """
    batches_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for title_id, cands in films.items():
            movie_id = title_id.split(":", 1)[1]
            batch = {
                "title": cands[0].title,
                "titleId": title_id,
                "link": f"https://www.imdb.com/title/{movie_id}/reviews",
                "site": "imdb",
                "createdAt": 0,
                "addedBy": "pipeline",
                "sentences": [
                    {
                        "id": c.example_id,
                        "text": c.sentence,
                        "context": c.context,
                        "reviewId": c.review_id,
                    }
                    for c in cands
                ],
            }
            (batches_dir / f"{movie_id}.json").write_text(json.dumps(batch, ensure_ascii=False))
            for c in cands:
                manifest.write(
                    json.dumps(
                        {"example_id": c.example_id, "title_id": title_id, "stratum": c.stratum}
                    )
                    + "\n"
                )
                n += 1
    return len(films), n
