import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import sentencepiece as spm

from src.tags import KEEP, align, apply_tags, tokenize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IGNORE_U16 = 0xFFFF
IGNORE_U8 = 0xFF

_sp = None
_tag_to_id = None
_keep_id = None
_max_len = None


def _init(max_len):
    global _sp, _tag_to_id, _keep_id, _max_len
    _sp = spm.SentencePieceProcessor()
    _sp.load(str(DATA / "tokenizer.model"))
    _tag_to_id = json.loads((DATA / "tag_vocab.json").read_text())["tag_to_id"]
    _keep_id = _tag_to_id[KEEP]
    _max_len = max_len


def _encode_state(words, tags):
    ids = [_sp.bos_id()]
    starts = [0]
    for word in words:
        pieces = _sp.encode(word)
        if not pieces:
            pieces = [_sp.unk_id()]
        if len(ids) + len(pieces) > _max_len:
            return None
        starts.append(len(ids))
        ids.extend(pieces)

    tag_arr = np.full(len(ids), IGNORE_U16, dtype=np.uint16)
    det_arr = np.full(len(ids), IGNORE_U8, dtype=np.uint8)
    n_oov = 0
    for pos, tag in zip(starts, tags):
        tid = _tag_to_id.get(tag)
        if tag == KEEP:
            tag_arr[pos] = _keep_id
            det_arr[pos] = 0
        elif tid is None:
            n_oov += 1
            det_arr[pos] = 1
        else:
            tag_arr[pos] = tid
            det_arr[pos] = 1
    return (np.asarray(ids, dtype=np.uint16), tag_arr, det_arr,
            len(tags), n_oov)


def _process(chunk):
    out = []
    n_unaligned = n_long = n_tags = n_oov = 0
    for line in chunk:
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 2:
            continue
        words, target = tokenize(parts[0]), tokenize(parts[1])
        if not words or not target:
            continue
        steps, ok = align(words, target)
        if not ok:
            n_unaligned += 1
            continue
        if not steps:
            steps = [[KEEP] * (len(words) + 1)]
        current = words
        for tags in steps:
            enc = _encode_state(current, tags)
            if enc is None:
                n_long += 1
            else:
                out.append(enc[:3])
                n_tags += enc[3]
                n_oov += enc[4]
            current = apply_tags(current, tags)
    return out, n_unaligned, n_long, n_tags, n_oov


def chunks(paths, limit, size=2000):
    buf = []
    n = 0
    budget = limit // len(paths) if limit else 0
    for path in paths:
        if not path.exists():
            print(f"  skip {path.name} (absent)", flush=True)
            continue
        start = n
        with path.open(encoding="utf-8") as f:
            for line in f:
                buf.append(line)
                n += 1
                if len(buf) >= size:
                    yield buf
                    buf = []
                if budget and n - start >= budget:
                    break
    if buf:
        yield buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    vocab = json.loads((DATA / "tag_vocab.json").read_text())
    out_dir = DATA / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    f_ids = (out_dir / f"{args.split}.input_ids.bin").open("wb")
    f_tags = (out_dir / f"{args.split}.tags.bin").open("wb")
    f_det = (out_dir / f"{args.split}.detect.bin").open("wb")
    offsets = [0]
    cursor = 0
    n_examples = n_unaligned = n_long = n_tags = n_oov = 0

    paths = [DATA / s for s in args.sources]
    print(f"encoding {args.sources} -> {args.split}, max_len={args.max_len}, "
          f"{args.workers} workers", flush=True)

    with Pool(args.workers, initializer=_init, initargs=(args.max_len,)) as pool:
        for out, u, l, t, o in pool.imap(_process, chunks(paths, args.limit),
                                         chunksize=1):
            n_unaligned += u
            n_long += l
            n_tags += t
            n_oov += o
            for ids, tag_arr, det_arr in out:
                ids.tofile(f_ids)
                tag_arr.tofile(f_tags)
                det_arr.tofile(f_det)
                cursor += len(ids)
                offsets.append(cursor)
                n_examples += 1
            if n_examples and n_examples // 500_000 != (n_examples - len(out)) // 500_000:
                print(f"  {n_examples:,} examples, {cursor:,} tokens", flush=True)

    f_ids.close()
    f_tags.close()
    f_det.close()
    np.asarray(offsets, dtype=np.uint64).tofile(out_dir / f"{args.split}.offsets.bin")

    meta = {
        "split": args.split,
        "sources": args.sources,
        "examples": n_examples,
        "tokens": cursor,
        "max_len": args.max_len,
        "vocab_size": 16000,
        "n_tags": vocab["n_tags"],
        "unaligned_pairs": n_unaligned,
        "dropped_too_long": n_long,
        "tag_oov_rate": round(n_oov / max(n_tags, 1), 5),
    }
    (out_dir / f"{args.split}.meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\nexamples   {n_examples:,}")
    print(f"tokens     {cursor:,}")
    print(f"unaligned  {n_unaligned:,}")
    print(f"too long   {n_long:,}")
    print(f"tag OOV    {100*n_oov/max(n_tags,1):.2f}%  "
          f"(detect=1, correction excluded from loss)")
    for name in ("input_ids", "tags", "detect", "offsets"):
        p = out_dir / f"{args.split}.{name}.bin"
        print(f"  {p.name:28s} {p.stat().st_size/1e6:8.1f} MB")


if __name__ == "__main__":
    main()
