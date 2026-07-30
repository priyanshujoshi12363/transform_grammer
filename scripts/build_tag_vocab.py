import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tags import (APPEND, BASIC_TAGS, KEEP, REPLACE, TRANSFORM_TAGS,
                      align, tokenize)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=2_000_000)
    ap.add_argument("--size", type=int, default=1500)
    ap.add_argument("--sources", nargs="*",
                    default=["train.tsv", "typos.tsv"])
    args = ap.parse_args()

    counts = Counter()
    n = solved = 0
    per_source = {}
    budget = args.pairs // len(args.sources)
    for name in args.sources:
        path = DATA / name
        if not path.exists():
            print(f"  skip {name} (absent)", flush=True)
            continue
        start = n
        with path.open(encoding="utf-8") as f:
            for line in f:
                if n - start >= budget:
                    break
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 2:
                    continue
                src, tgt = tokenize(parts[0]), tokenize(parts[1])
                if not src or not tgt:
                    continue
                n += 1
                steps, success = align(src, tgt)
                if not success:
                    continue
                solved += 1
                for tags in steps:
                    for tag in tags:
                        counts[tag] += 1
        per_source[name] = n - start
        print(f"  {name}: {n - start:,} pairs, {len(counts):,} distinct tags so far",
              flush=True)

    open_tags = [(t, c) for t, c in counts.items()
                 if t.startswith(APPEND) or t.startswith(REPLACE)]
    open_tags.sort(key=lambda x: -x[1])
    total_open = sum(c for _, c in open_tags)

    print(f"\npairs {n:,}  aligned {solved:,} ({100*solved/n:.2f}%)")
    print(f"distinct APPEND/REPLACE tags: {len(open_tags):,}")
    print("\ncoverage of all APPEND/REPLACE occurrences by vocab size:")
    running = 0
    marks = [250, 500, 1000, 1500, 2000, 3000, 5000, 8000]
    idx = 0
    for i, (_, c) in enumerate(open_tags, 1):
        running += c
        while idx < len(marks) and i == marks[idx]:
            print(f"  top {marks[idx]:>5,}: {100*running/total_open:5.2f}%")
            idx += 1

    kept = [t for t, _ in open_tags[:args.size]]
    vocab = [KEEP]
    vocab += [t for t in BASIC_TAGS if t != KEEP]
    vocab += list(TRANSFORM_TAGS)
    vocab += kept
    mapping = {tag: i for i, tag in enumerate(vocab)}

    covered = sum(c for t, c in open_tags[:args.size])
    out = DATA / "tag_vocab.json"
    out.write_text(json.dumps({
        "tags": vocab,
        "tag_to_id": mapping,
        "n_tags": len(vocab),
        "n_basic": len(BASIC_TAGS),
        "n_transform": len(TRANSFORM_TAGS),
        "n_open": len(kept),
        "open_coverage": round(covered / total_open, 4),
        "pairs_scanned": n,
    }, indent=2))

    print(f"\nvocab written to {out}")
    print(f"  total tags      {len(vocab):,}")
    print(f"  basic           {len(BASIC_TAGS)}")
    print(f"  transforms      {len(TRANSFORM_TAGS)}")
    print(f"  append/replace  {len(kept):,}")
    print(f"  open coverage   {100*covered/total_open:.2f}%")
    print(f"  head params     {len(vocab)} x 256 = {len(vocab)*256/1e6:.2f}M")
    print("\ntop 20 open tags:")
    for tag, count in open_tags[:20]:
        print(f"  {tag:26s} {count:>9,}")


if __name__ == "__main__":
    main()
