"""LLM labeller: request building, reply parsing and result collection.

Uses stand-in batch results shaped like the SDK's, so no API key is needed.
"""

import json
from types import SimpleNamespace as Ns

from spoiler_shield.data.sources import imdb_examples
from spoiler_shield.data.splits import split_of
from spoiler_shield.data.titles import load_imdb_titles
from spoiler_shield.labeling import llm


def _result(custom_id, text="", kind="succeeded", stop="end_turn"):
    usage = Ns(
        input_tokens=100,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=50,
        output_tokens=40,
    )
    msg = Ns(content=[Ns(type="text", text=text)], stop_reason=stop, usage=usage)
    return Ns(custom_id=custom_id, result=Ns(type=kind, message=msg))


def test_build_params_shape():
    p = llm.build_params(
        "Coco",
        "A boy visits the Land of the Dead.",
        [(0, "Loved it."), (3, "He dies.")],
        model="claude-opus-5-5",
        effort="low",
    )
    assert p["model"] == "claude-opus-5-5"
    assert p["output_config"]["effort"] == "low"
    assert p["output_config"]["format"]["type"] == "json_schema"
    first, second = p["messages"][0]["content"]
    assert first["cache_control"] == {"type": "ephemeral"}  # synopsis is the cached prefix
    assert "Coco" in first["text"] and "Land of the Dead" in first["text"]
    assert "0. Loved it.\n1. He dies." in second["text"]  # renumbered 0..n-1
    assert "thinking" not in p and "temperature" not in p


def test_parse_labels_requires_every_sentence():
    ok = json.dumps(
        {
            "labels": [
                {"i": 1, "spoiler": True, "confident": False},
                {"i": 0, "spoiler": False, "confident": True},
            ]
        }
    )
    assert llm.parse_labels(ok, 2) == [(False, True), (True, False)]
    missing = json.dumps({"labels": [{"i": 0, "spoiler": False, "confident": True}]})
    assert llm.parse_labels(missing, 2) is None
    assert llm.parse_labels("not json", 1) is None


def test_collect_writes_rows_and_counts_failures(tmp_path):
    jobs = {
        "r1": {"custom_id": "r1", "review_id": "tt1:u:1", "sentences": [[0, "a"], [2, "b"]]},
        "r2": {"custom_id": "r2", "review_id": "tt1:u:2", "sentences": [[0, "c"]]},
        "r3": {"custom_id": "r3", "review_id": "tt1:u:3", "sentences": [[0, "d"]]},
    }
    reply = json.dumps(
        {
            "labels": [
                {"i": 0, "spoiler": False, "confident": True},
                {"i": 1, "spoiler": True, "confident": False},
            ]
        }
    )
    results = [
        _result("r1", reply),
        _result("r2", stop="refusal"),
        _result("r3", kind="errored"),
        _result("zz", reply),
    ]
    out = tmp_path / "labels.jsonl"
    report = llm.collect(results, jobs, out, "claude-opus-5-5")
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["example_id"] for r in rows] == ["imdb:tt1:u:1:0", "imdb:tt1:u:1:2"]
    assert [r["label"] for r in rows] == [0, 1]
    assert report.labelled_reviews == 1 and report.spoiler_sentences == 1
    assert report.low_confidence == 1
    assert report.failed == {"refusal": 1, "errored": 1, "unknown_id": 1}
    assert report.cache_read_tokens == 100

    assert llm.load_llm_labels(out) == {"imdb:tt1:u:1:0": 0}
    assert llm.load_llm_labels(out, confident_only=False) == {
        "imdb:tt1:u:1:0": 0,
        "imdb:tt1:u:1:2": 1,
    }


def test_plan_skips_test_films_and_merges_back(tmp_path):
    titles = load_imdb_titles()
    train = [m for m in titles if split_of(f"imdb:{m}") == "train"][:2]
    test = [m for m in titles if split_of(f"imdb:{m}") == "test"][:1]
    reviews, details = tmp_path / "reviews.json", tmp_path / "details.json"
    lines = []
    for m in train + test:
        for k in range(3):
            lines.append(
                {
                    "movie_id": m,
                    "user_id": f"u{k}",
                    "is_spoiler": True,
                    "review_text": "Great opening scene here. Then the hero dies at the end.",
                }
            )
        lines.append(
            {
                "movie_id": m,
                "user_id": "clean",
                "is_spoiler": False,
                "review_text": "Lovely music throughout the film.",
            }
        )
    reviews.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    details.write_text(
        "\n".join(
            json.dumps({"movie_id": m, "plot_synopsis": "Things happen.", "plot_summary": ""})
            for m in train + test
        )
        + "\n"
    )

    jobs = llm.plan_jobs(reviews, details, n_reviews=100)
    assert {j.movie_id for j in jobs} == set(train)  # never the test film
    assert all(len(j.sentences) == 2 for j in jobs)
    est = llm.estimate_cost(jobs)
    assert est.requests == len(jobs) == 6
    assert est.batch_cost_usd["claude-haiku-5-5"] < est.batch_cost_usd["claude-opus-5-5"]

    llm.save_jobs(jobs, tmp_path / "jobs.jsonl")
    loaded = llm.load_jobs(tmp_path / "jobs.jsonl")
    reply = json.dumps(
        {
            "labels": [
                {"i": 0, "spoiler": False, "confident": True},
                {"i": 1, "spoiler": True, "confident": True},
            ]
        }
    )
    llm.collect([_result(cid, reply) for cid in loaded], loaded, tmp_path / "l.jsonl", "m")
    labels = llm.load_llm_labels(tmp_path / "l.jsonl")

    rows = list(imdb_examples(reviews, llm_labels=labels))
    flagged_train = [
        r
        for r in rows
        if r.title_id in {f"imdb:{m}" for m in train} and "clean" not in (r.review_id or "")
    ]
    assert [r.label for r in flagged_train[:2]] == [0, 1]
    assert all(
        r.label is None
        for r in rows
        if r.title_id == f"imdb:{test[0]}" and "clean" not in (r.review_id or "")
    )
    assert all(r.label == 0 for r in rows if "clean" in (r.review_id or ""))
