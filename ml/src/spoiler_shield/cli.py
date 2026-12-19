"""Command-line entry point: ``spoiler-shield <command>``."""

from __future__ import annotations

import argparse
import itertools
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spoiler-shield", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print the package version.")

    spike = sub.add_parser(
        "spike-model",
        help="Build the Phase 0 stand-in model: MiniLM-L6 architecture, random weights, int8 ONNX.",
    )
    spike.add_argument("--out", default="../extension/public/models/spike", help="Output directory")
    spike.add_argument("--seed", type=int, default=0)

    dl = sub.add_parser(
        "download", help="Download raw datasets into data/raw and verify checksums."
    )
    dl.add_argument("sources", nargs="*", help="Source names (default: all)")
    dl.add_argument("--raw-dir", type=Path, default=Path("../data/raw"))
    dl.add_argument("--force", action="store_true", help="Download again even if verified")

    prep = sub.add_parser("prepare", help="Convert raw datasets into one examples.jsonl file.")
    prep.add_argument("--goodreads", type=Path, help="goodreads_reviews_spoiler.json(.gz)")
    prep.add_argument("--goodreads-works", type=Path, help="goodreads_book_works.json.gz (titles)")
    prep.add_argument("--imdb", type=Path, help="IMDB_reviews.json")
    prep.add_argument(
        "--title-fraction", type=float, default=1.0, help="Keep this share of titles (grouped)"
    )
    prep.add_argument("--out", type=Path, default=Path("../data/processed/examples.jsonl"))

    gold = sub.add_parser("gold-candidates", help="Sample gold-set sentences from held-out films.")
    gold.add_argument("--imdb", type=Path, default=Path("../data/raw/IMDB_reviews.json"))
    gold.add_argument("--films", type=int, default=25)
    gold.add_argument("--batches-dir", type=Path, default=Path("../data/gold/batches"))
    gold.add_argument(
        "--manifest", type=Path, default=Path("../docs/gold/imdb-gold-manifest.jsonl")
    )

    base = sub.add_parser("baselines", help="Fit the baselines and write an evaluation report.")
    base.add_argument("--data", type=Path, default=Path("../data/processed/examples.jsonl"))
    base.add_argument("--out", type=Path, default=Path("../docs/results/phase1-baselines.md"))
    base.add_argument("--target-recall", type=float, default=0.9)
    base.add_argument(
        "--max-per-split", type=int, default=None, help="Deterministic subsample per split"
    )
    base.add_argument("--split", choices=["val", "test"], default="val")
    base.add_argument("--release", action="store_true", help="Required to report on the test split")
    return parser


def _prepare(args: argparse.Namespace) -> int:
    from spoiler_shield.data.schema import write_jsonl
    from spoiler_shield.data.sources import goodreads_examples, goodreads_titles, imdb_examples
    from spoiler_shield.data.splits import in_title_sample

    if not args.goodreads and not args.imdb:
        print("prepare: give --goodreads and/or --imdb", file=sys.stderr)
        return 2
    streams = []

    def keep(title_id: str) -> bool:
        return in_title_sample(title_id, args.title_fraction)

    if args.goodreads:
        titles = goodreads_titles(args.goodreads_works) if args.goodreads_works else {}
        streams.append(goodreads_examples(args.goodreads, titles=titles, keep_title=keep))
    if args.imdb:
        streams.append(imdb_examples(args.imdb))
    counts: Counter[tuple[str, str]] = Counter()

    def counted():
        for ex in itertools.chain(*streams):
            counts[(ex.source, str(ex.label))] += 1
            yield ex

    titled = Counter()

    def tracked():
        for ex in counted():
            titled[bool(ex.title)] += 1
            yield ex

    n = write_jsonl(args.out, tracked())
    print(f"wrote {n} examples to {args.out}; {titled[True] / max(n, 1):.0%} have a title")
    for (source, label), c in sorted(counts.items()):
        print(f"  {source:10s} label={label:5s} {c}")
    return 0


def _baselines(args: argparse.Namespace) -> int:
    from spoiler_shield.baselines import KeywordRules, TfidfLogReg
    from spoiler_shield.data.schema import Example, read_jsonl
    from spoiler_shield.data.splits import Split, assign_splits, subsample
    from spoiler_shield.eval.report import render_markdown, run_ladder

    splits: dict[Split, list[Example]] = assign_splits(read_jsonl(args.data))
    if args.max_per_split:
        splits = {k: subsample(v, args.max_per_split) for k, v in splits.items()}
    reports = run_ladder(
        [KeywordRules(), TfidfLogReg()],
        splits,
        target_recall=args.target_recall,
        report_split=args.split,
        allow_test=args.release,
    )
    sizes = ", ".join(f"{k} {len(v)}" for k, v in splits.items())
    md = render_markdown(
        reports,
        title="Phase 1 baselines",
        notes=[f"Data: {args.data} ({sizes} sentences, split by title)."],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md)
    print(md)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "version":
        from spoiler_shield import __version__

        print(__version__)
        return 0
    if args.command == "spike-model":
        # Imported lazily: needs the heavy 'train' extra.
        from spoiler_shield.export.spike import build_spike_model

        build_spike_model(out_dir=args.out, seed=args.seed)
        return 0
    if args.command == "download":
        from spoiler_shield.data.download import SOURCES, download

        for name in args.sources or list(SOURCES):
            download(name, args.raw_dir, force=args.force)
        return 0
    if args.command == "prepare":
        return _prepare(args)
    if args.command == "gold-candidates":
        from spoiler_shield.data.gold import build_gold_candidates, write_gold_outputs

        films = build_gold_candidates(args.imdb, n_films=args.films)
        n_films, n = write_gold_outputs(films, args.batches_dir, args.manifest)
        print(f"wrote {n} candidate sentences from {n_films} held-out films")
        return 0
    if args.command == "baselines":
        return _baselines(args)
    return 1  # pragma: no cover - argparse enforces a known command


if __name__ == "__main__":
    sys.exit(main())
