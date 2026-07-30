import argparse
import hashlib
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.noise import corrupt
from src.tags import align, detokenize, tokenize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=1_500_000)
    ap.add_argument("--dev-pairs", type=int, default=5000)
    ap.add_argument("--min-words", type=int, default=4)
    ap.add_argument("--max-words", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--source", default="train.tsv")
    ap.add_argument("--check-align", type=int, default=20000)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    src = DATA / args.source
    out_train = DATA / "typos.tsv"
    out_dev = DATA / "typos_dev.tsv"

    seen = set()
    counts = Counter()
    n_errors_hist = Counter()
    n_written = n_dev = n_skipped = 0
    samples = []

    align_ok = align_tried = 0

    ft = out_train.open("w", encoding="utf-8", newline="\n")
    fd = out_dev.open("w", encoding="utf-8", newline="\n")
    try:
        with src.open(encoding="utf-8") as f:
            for line in f:
                if n_written >= args.pairs:
                    break
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 2:
                    continue
                clean = parts[1]
                words = tokenize(clean)
                if not (args.min_words <= len(words) <= args.max_words):
                    n_skipped += 1
                    continue

                key = int.from_bytes(
                    hashlib.blake2b(clean.encode(), digest_size=8).digest(), "big")
                if key in seen:
                    continue
                seen.add(key)

                bad_words, applied = corrupt(words, rng)
                if not applied or bad_words == words:
                    n_skipped += 1
                    continue

                wrong = detokenize(bad_words)
                correct = detokenize(words)
                if wrong == correct:
                    n_skipped += 1
                    continue

                for tag in applied:
                    counts[tag] += 1
                n_errors_hist[len(applied)] += 1

                if align_tried < args.check_align:
                    align_tried += 1
                    _, ok = align(tokenize(wrong), tokenize(correct))
                    align_ok += ok

                line_out = f"{wrong}\t{correct}\n"
                if n_dev < args.dev_pairs and key % 97 == 0:
                    fd.write(line_out)
                    n_dev += 1
                else:
                    ft.write(line_out)
                    n_written += 1

                if len(samples) < 15 and rng.random() < 0.01:
                    samples.append((wrong, correct, applied))

                if n_written % 250_000 == 0 and n_written:
                    print(f"  {n_written:,} written", flush=True)
    finally:
        ft.close()
        fd.close()

    total_errors = sum(counts.values())
    print(f"\nwrote {n_written:,} train -> {out_train}")
    print(f"wrote {n_dev:,} dev   -> {out_dev}")
    print(f"skipped {n_skipped:,} source sentences")
    print(f"size {out_train.stat().st_size/1e6:.0f} MB")

    print(f"\nerrors per sentence")
    for k in sorted(n_errors_hist):
        v = n_errors_hist[k]
        print(f"  {k}: {v:>9,} ({100*v/max(sum(n_errors_hist.values()),1):5.1f}%)")

    print(f"\nerror type distribution ({total_errors:,} errors)")
    for tag, c in counts.most_common():
        print(f"  {tag:14s} {c:>9,} ({100*c/total_errors:5.1f}%)")

    if align_tried:
        print(f"\ntag-alignment check on {align_tried:,} generated pairs")
        print(f"  round-trip exact {align_ok:,} ({100*align_ok/align_tried:.2f}%)")

    print("\nsamples")
    for wrong, correct, applied in samples:
        print(f"  W: {wrong[:110]}")
        print(f"  C: {correct[:110]}")
        print(f"     {applied}\n")


if __name__ == "__main__":
    main()
