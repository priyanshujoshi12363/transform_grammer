"""Turn raw C4-200M parquet into a single training-ready TSV.

    python scripts/clean_c4200m.py

Output:
    data/train.tsv          wrong <TAB> correct
    data/dev.tsv            same format, held out, distribution-matched
    data/clean_report.json  exactly what was dropped and why

C4-200M is machine-generated (a corruption model applied to C4), so its noise is
specific and predictable. The filters below target what is actually in it, in
cheap-to-expensive order so the slow one only sees survivors.

THE FILTER THAT MATTERS MOST is `edit_ratio`. We are training a *tagging* model:
every correction must be expressible as per-token edit tags. A pair whose
"correction" rewrites half the sentence cannot be represented that way at all --
it is not hard training data, it is unlearnable noise, and it teaches the model
to make sweeping changes. Dropping those is the single biggest quality win
available in preprocessing.
"""

import argparse
import difflib
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "c4_200m"
OUT = ROOT / "data"

# Text normalisation: fold typography that would waste rare BPE tokens.
_SMART = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "–": "-", "—": "-", "―": "-", "−": "-",
    "…": "...", " ": " ", "​": "", "﻿": "",
    "′": "'", "″": '"',
}
_SMART_RE = re.compile("|".join(map(re.escape, _SMART)))
_WS_RE = re.compile(r"\s+")

_URL_RE = re.compile(r"https?://|www\.|\S+@\S+\.\S+")
_HTML_RE = re.compile(r"<[a-zA-Z/][^>]{0,40}>|&[a-z]{2,6};|&#\d{2,5};")
_LIST_MARKER_RE = re.compile(r"^\s*(?:\d{1,3}[.)]|[-*•])\s+")
_DIGIT_RUN_RE = re.compile(r"\d{7,}")


def normalise(s: str) -> str:
    """Fold typography, flatten whitespace. Must run before the TSV write:
    a literal tab or newline in a field would corrupt the file format."""
    s = _SMART_RE.sub(lambda m: _SMART[m.group()], s)
    return _WS_RE.sub(" ", s).strip()


def alpha_ratio(s: str) -> float:
    if not s:
        return 0.0
    return sum(c.isalpha() or c.isspace() for c in s) / len(s)


def ascii_ratio(s: str) -> float:
    if not s:
        return 0.0
    return sum(c.isascii() for c in s) / len(s)


def edit_stats(wrong_words: list[str], correct_words: list[str]) -> tuple[float, int]:
    """(fraction of target words touched, number of separate edit spans)."""
    sm = difflib.SequenceMatcher(a=wrong_words, b=correct_words, autojunk=False)
    changed = 0
    spans = 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal":
            changed += max(i2 - i1, j2 - j1)
            spans += 1
    return changed / max(len(correct_words), 1), spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--max-words", type=int, default=48,
                    help="48 words ~= 64 BPE tokens once typos split into pieces")
    ap.add_argument("--max-edit-ratio", type=float, default=0.40,
                    help="reject pairs where more than this fraction of the "
                         "target is rewritten -- not expressible as edit tags")
    ap.add_argument("--max-edit-spans", type=int, default=6)
    ap.add_argument("--min-ascii", type=float, default=0.95)
    ap.add_argument("--min-alpha", type=float, default=0.60)
    ap.add_argument("--clean-frac", type=float, default=0.15,
                    help="target fraction of train that is already-correct "
                         "(wrong == correct). C4-200M supplies only ~0.9%% of "
                         "these on its own, so we inject the rest -- see below.")
    ap.add_argument("--dev-every", type=int, default=1000,
                    help="1/N of clean pairs held out as dev")
    args = ap.parse_args()

    shards = sorted(RAW.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no parquet files in {RAW} -- run download_data.py first")

    OUT.mkdir(parents=True, exist_ok=True)
    train_path, dev_path = OUT / "train.tsv", OUT / "dev.tsv"

    # C4-200M is ~99% error-bearing: it almost never gives us a sentence that
    # needs no change. Train on that as-is and the model learns "always edit
    # something" -- the overcorrection failure mode. So for every N kept
    # error pairs we also emit (correct, correct) as its own example, teaching
    # the model that leaving text alone is the common, correct action.
    #   want clean/(clean+errors) = f  =>  inject f/(1-f) per error pair
    inject_rate = args.clean_frac / max(1.0 - args.clean_frac, 1e-9)
    inject_permille = round(inject_rate * 1000)

    drop = Counter()
    seen: set[int] = set()
    n_read = n_train = n_dev = n_identical = n_injected = 0

    train_f = train_path.open("w", encoding="utf-8", newline="\n")
    dev_f = dev_path.open("w", encoding="utf-8", newline="\n")

    try:
        for shard in shards:
            print(f"[{shard.name}] ...", flush=True)
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=50_000,
                                                            columns=["input", "output"]):
                for wrong, correct in zip(batch.column("input").to_pylist(),
                                          batch.column("output").to_pylist()):
                    n_read += 1

                    if wrong is None or correct is None:
                        drop["null"] += 1
                        continue

                    wrong, correct = normalise(wrong), normalise(correct)
                    if not wrong or not correct:
                        drop["empty"] += 1
                        continue

                    ww, cw = wrong.split(), correct.split()
                    if not (args.min_words <= len(cw) <= args.max_words):
                        drop["length"] += 1
                        continue
                    if not 0.5 <= len(ww) / len(cw) <= 2.0:
                        drop["length_ratio"] += 1
                        continue
                    if ascii_ratio(correct) < args.min_ascii:
                        drop["non_ascii"] += 1
                        continue
                    if alpha_ratio(correct) < args.min_alpha:
                        drop["not_prose"] += 1
                        continue
                    if _URL_RE.search(wrong) or _URL_RE.search(correct):
                        drop["url_email"] += 1
                        continue
                    if _HTML_RE.search(wrong) or _HTML_RE.search(correct):
                        drop["html"] += 1
                        continue
                    if _DIGIT_RUN_RE.search(correct):
                        drop["digit_run"] += 1
                        continue
                    # C4-200M artefact: the "correction" bolts on a list marker.
                    if _LIST_MARKER_RE.match(correct) and not _LIST_MARKER_RE.match(wrong):
                        drop["added_list_marker"] += 1
                        continue

                    identical = wrong == correct
                    if not identical:
                        ratio, spans = edit_stats(ww, cw)
                        if ratio > args.max_edit_ratio:
                            drop["edit_ratio_too_big"] += 1
                            continue
                        if spans > args.max_edit_spans:
                            drop["too_many_edit_spans"] += 1
                            continue

                    key = int.from_bytes(
                        hashlib.blake2b(f"{wrong}\t{correct}".encode(),
                                        digest_size=8).digest(), "big")
                    if key in seen:
                        drop["duplicate"] += 1
                        continue
                    seen.add(key)

                    line = f"{wrong}\t{correct}\n"
                    if key % args.dev_every == 0:
                        dev_f.write(line)
                        n_dev += 1
                    else:
                        train_f.write(line)
                        n_train += 1
                        if identical:
                            n_identical += 1

                    # Inject the matching no-change example. Keyed off the hash
                    # so the choice is deterministic and re-runs reproduce.
                    if not identical and (key >> 20) % 1000 < inject_permille:
                        ckey = int.from_bytes(
                            hashlib.blake2b(f"{correct}\t{correct}".encode(),
                                            digest_size=8).digest(), "big")
                        if ckey not in seen:
                            seen.add(ckey)
                            clean_line = f"{correct}\t{correct}\n"
                            if ckey % args.dev_every == 0:
                                dev_f.write(clean_line)
                                n_dev += 1
                            else:
                                train_f.write(clean_line)
                                n_train += 1
                                n_identical += 1
                                n_injected += 1

            print(f"  read {n_read:,}  kept {n_train + n_dev:,}", flush=True)
    finally:
        train_f.close()
        dev_f.close()

    kept = n_train + n_dev
    report = {
        "rows_read": n_read,
        "kept_total": kept,
        "kept_train": n_train,
        "kept_dev": n_dev,
        "keep_rate": round(kept / max(n_read, 1), 4),
        "identical_in_train": n_identical,
        "identical_frac_of_train": round(n_identical / max(n_train, 1), 4),
        "clean_pairs_injected": n_injected,
        "dropped": dict(drop.most_common()),
        "settings": vars(args),
    }
    (OUT / "clean_report.json").write_text(json.dumps(report, indent=2))

    print(f"\n{'='*58}\nread    {n_read:,}")
    print(f"kept    {kept:,}  ({100*kept/max(n_read,1):.1f}%)")
    print(f"  train {n_train:,}   ({train_path})")
    print(f"  dev   {n_dev:,}   ({dev_path})")
    print(f"  no-change pairs in train: {n_identical:,} "
          f"({100*n_identical/max(n_train,1):.1f}%)  "
          f"[{n_injected:,} injected, {n_identical-n_injected:,} native]")
    print(f"\ndropped {sum(drop.values()):,}")
    for reason, count in drop.most_common():
        print(f"  {reason:24s} {count:>10,}  ({100*count/max(n_read,1):5.2f}%)")


if __name__ == "__main__":
    main()
