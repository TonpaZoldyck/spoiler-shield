import json

from spoiler_shield.data.gold import build_gold_candidates, write_gold_outputs
from spoiler_shield.data.splits import split_of
from spoiler_shield.data.titles import (
    ENGLISH_TITLE_OVERRIDES,
    load_imdb_titles,
    normalise_imdb_id,
    pick_title,
)


def test_pick_title_prefers_english():
    assert pick_title([("ja", "千と千尋の神隠し"), ("en", "Spirited Away")]) == "Spirited Away"
    assert pick_title([("ko", "아가씨")]) == "아가씨"


def test_normalise_imdb_id():
    assert normalise_imdb_id(" tt0104014/ ") == "tt0104014"


def test_committed_titles_cover_the_dataset_in_english():
    titles = load_imdb_titles()
    assert len(titles) >= 1500
    assert titles["tt0111161"] == "The Shawshank Redemption"
    for imdb_id, english in ENGLISH_TITLE_OVERRIDES.items():
        assert titles[imdb_id] == english


def _films_in(split: str, n: int) -> list[str]:
    ids = [f"tt{i:07d}" for i in range(1, 5000)]
    return [i for i in ids if split_of(f"imdb:{i}") == split][:n]


def test_gold_candidates_come_only_from_test_films(tmp_path):
    test_films = _films_in("test", 3)
    train_films = _films_in("train", 2)
    titles = {m: f"Film {m}" for m in test_films + train_films}
    lines = []
    for m in test_films + train_films:
        for r in range(6):
            for flagged in (True, False):
                text = " ".join(
                    f"Sentence number {k} about review {r} of this film here." for k in range(4)
                )
                lines.append(
                    {
                        "movie_id": m,
                        "user_id": f"u{r}{flagged}",
                        "is_spoiler": flagged,
                        "review_text": text,
                    }
                )
    path = tmp_path / "reviews.json"
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")

    films = build_gold_candidates(
        path, n_films=10, flagged_per_film=4, unflagged_per_film=2, titles=titles
    )
    assert set(films) == {f"imdb:{m}" for m in test_films}
    for cands in films.values():
        assert [c.stratum for c in cands].count("flagged") == 4
        assert [c.stratum for c in cands].count("unflagged") == 2
        per_review: dict[str, int] = {}
        for c in cands:
            per_review[c.review_id] = per_review.get(c.review_id, 0) + 1
        assert max(per_review.values()) <= 2
        assert all(c.title.startswith("Film ") for c in cands)

    again = build_gold_candidates(
        path, n_films=10, flagged_per_film=4, unflagged_per_film=2, titles=titles
    )
    assert again == films  # deterministic

    n_films, n = write_gold_outputs(films, tmp_path / "batches", tmp_path / "manifest.jsonl")
    assert (n_films, n) == (3, 18)
    batch = json.loads(next((tmp_path / "batches").iterdir()).read_text())
    assert batch["site"] == "imdb" and batch["titleId"].startswith("imdb:")
    assert {"id", "text", "context", "reviewId"} <= set(batch["sentences"][0])
