"""Converters from raw public datasets to ``Example`` rows.

Formats follow each dataset's published description. They have not yet been
checked against the real files, because the dataset hosts are unreachable from
the build environment (tracker task P1.1). Re-verify field names when the
downloads land.

* **Goodreads spoilers** (Wan et al., ACL 2019): one JSON object per line, with
  ``review_sentences`` as ``[[label, sentence], ...]`` where label 1 means the
  reviewer tagged that sentence as a spoiler.
* **IMDB Spoiler Dataset** (Misra): one JSON object per line with
  ``is_spoiler`` for the **whole review**. Sentences from reviews flagged as
  spoilers stay unlabelled until the Phase 2 LLM labeller assigns
  sentence-level labels. Sentences from unflagged reviews are labelled 0, a
  weak but mostly reliable negative.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

from spoiler_shield.data.cleaning import clean_sentence, is_usable
from spoiler_shield.data.schema import Example
from spoiler_shield.data.segment import split_sentences
from spoiler_shield.data.titles import load_imdb_titles, normalise_imdb_id


def _open_text(path: str | Path) -> IO[str]:
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def _json_lines(path: str | Path) -> Iterator[dict[str, Any]]:
    with _open_text(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def goodreads_titles(works_path: str | Path) -> dict[str, str]:
    """Map Goodreads book ids to titles from ``goodreads_book_works.json.gz``.

    The works file names each work's *best* edition, so reviews of other
    editions stay untitled. Coverage is reported by ``prepare``.
    """
    titles: dict[str, str] = {}
    for work in _json_lines(works_path):
        book_id = str(work.get("best_book_id") or "")
        title = (work.get("original_title") or "").strip()
        if book_id and title:
            titles[book_id] = title
    return titles


def goodreads_examples(
    path: str | Path,
    titles: dict[str, str] | None = None,
    keep_title: Callable[[str], bool] | None = None,
) -> Iterator[Example]:
    """Sentence-level examples from ``goodreads_reviews_spoiler.json(.gz)``.

    ``keep_title`` filters by title id before any sentence work, which is how
    ``prepare`` takes a title-grouped sample of the 17M-sentence corpus.
    """
    titles = titles or {}
    for review in _json_lines(path):
        book_id = str(review["book_id"])
        if keep_title is not None and not keep_title(f"goodreads:{book_id}"):
            continue
        review_id = str(review["review_id"])
        previous = ""
        for i, (label, raw) in enumerate(review["review_sentences"]):
            sentence = clean_sentence(raw)
            if not is_usable(sentence):
                continue
            yield Example(
                example_id=f"goodreads:{review_id}:{i}",
                source="goodreads",
                title_id=f"goodreads:{book_id}",
                title=titles.get(book_id, ""),
                sentence=sentence,
                context=previous,
                label=1 if int(label) == 1 else 0,
                review_id=review_id,
            )
            previous = sentence


def imdb_review_id(review: dict[str, Any], line_no: int) -> str:
    """Stable review id: movie, user and line number in ``IMDB_reviews.json``."""
    movie_id = normalise_imdb_id(str(review["movie_id"]))
    return f"{movie_id}:{review.get('user_id', 'anon')}:{line_no}"


def imdb_review_sentences(review_text: str) -> list[tuple[int, str, str]]:
    """(index, sentence, previous sentence) for each usable sentence of a review.

    Shared by the converter and the LLM labeller so example ids always agree.
    """
    out: list[tuple[int, str, str]] = []
    previous = ""
    for i, raw in enumerate(split_sentences(review_text)):
        sentence = clean_sentence(raw)
        if not is_usable(sentence):
            continue
        out.append((i, sentence, previous))
        previous = sentence
    return out


def imdb_examples(
    path: str | Path,
    titles: dict[str, str] | None = None,
    llm_labels: dict[str, int] | None = None,
) -> Iterator[Example]:
    """Examples from ``IMDB_reviews.json``.

    Sentences from unflagged reviews are labelled 0. Sentences from flagged
    reviews take their label from ``llm_labels`` (example id to 0 or 1) when
    present, and stay unlabelled otherwise. Titles default to the committed
    Wikidata lookup in ``imdb_titles.json``.
    """
    titles = load_imdb_titles() if titles is None else titles
    llm_labels = llm_labels or {}
    for n, review in enumerate(_json_lines(path)):
        movie_id = normalise_imdb_id(str(review["movie_id"]))
        review_id = imdb_review_id(review, n)
        flagged = bool(review["is_spoiler"])
        for i, sentence, previous in imdb_review_sentences(review["review_text"]):
            example_id = f"imdb:{review_id}:{i}"
            label = llm_labels.get(example_id) if flagged else 0
            yield Example(
                example_id=example_id,
                source="imdb",
                title_id=f"imdb:{movie_id}",
                title=titles.get(movie_id, ""),
                sentence=sentence,
                context=previous,
                label=label,  # type: ignore[arg-type]
                review_id=review_id,
            )
