import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tags import KEEP, align, apply_tags, tokenize

CASES = [
    ("i was board yesturday", "I was bored yesterday"),
    ("he go to school", "He goes to school"),
    ("their going to the park", "They're going to the park"),
    ("the the cat sat", "the cat sat"),
    ("some thing happened", "something happened"),
    ("alot of people", "a lot of people"),
    ("three cat ran", "three cats ran"),
    ("i have went there", "I have gone there"),
    ("she writeing a letter", "she is writing a letter"),
    ("recieve the pakage", "receive the package"),
    ("its a nice day", "it's a nice day"),
    ("usa is big", "USA is big"),
    ("The Cat", "the cat"),
    ("many informations", "much information"),
    ("he runned fast", "he ran fast"),
]

print("=== handcrafted cases ===")
ok = 0
for wrong, correct in CASES:
    src, tgt = tokenize(wrong), tokenize(correct)
    steps, success = align(src, tgt)
    result = src
    for tags in steps:
        result = apply_tags(result, tags)
    good = result == tgt
    ok += good
    print(f"{'PASS' if good else 'FAIL'} [{len(steps)} it] {wrong!r} -> {correct!r}")
    if not good:
        print(f"     got {result}")
        print(f"     want {tgt}")
    else:
        shown = [t for t in steps[0] if t != KEEP] if steps else []
        print(f"     tags {shown}")
print(f"{ok}/{len(CASES)} passed\n")

path = Path(__file__).resolve().parent.parent / "data" / "train.tsv"
if not path.exists():
    sys.exit("no data/train.tsv")

limit = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
n = solved = 0
iters = Counter()
tag_counts = Counter()
with path.open(encoding="utf-8") as f:
    for line in f:
        if n >= limit:
            break
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 2:
            continue
        src, tgt = tokenize(parts[0]), tokenize(parts[1])
        if not src or not tgt:
            continue
        n += 1
        steps, success = align(src, tgt)
        solved += success
        iters[len(steps)] += 1
        if success:
            for tags in steps:
                for t in tags:
                    tag_counts[t] += 1

print(f"=== {n:,} real pairs from train.tsv ===")
print(f"round-trip exact: {solved:,} ({100*solved/n:.2f}%)")
print("iterations needed:")
for k in sorted(iters):
    print(f"  {k}: {iters[k]:,} ({100*iters[k]/n:.1f}%)")
print(f"\ndistinct tags seen: {len(tag_counts):,}")
print("top 25:")
for tag, count in tag_counts.most_common(25):
    print(f"  {tag:28s} {count:>9,}")
