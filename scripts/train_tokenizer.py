import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sentencepiece as spm

from src.tags import tokenize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

PROBES = [
    ("yesterday", "yesturday"), ("receive", "recieve"), ("believe", "beleive"),
    ("definitely", "definately"), ("separate", "seperate"),
    ("because", "becuase"), ("friend", "freind"), ("weird", "wierd"),
    ("government", "goverment"), ("beginning", "begining"),
    ("board", "bored"), ("their", "thier"), ("people", "poeple"),
    ("something", "somthing"), ("probably", "probaly"),
]


def build_corpus(sources, out_path, limit):
    n = 0
    per_source = {}
    with out_path.open("w", encoding="utf-8") as fout:
        for tsv in sources:
            if not tsv.exists():
                print(f"    skip {tsv.name} (absent)", flush=True)
                continue
            start = n
            budget = limit // len(sources)
            with tsv.open(encoding="utf-8") as fin:
                for line in fin:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) != 2:
                        continue
                    wrong, correct = parts
                    fout.write(" ".join(tokenize(wrong)) + "\n")
                    n += 1
                    if correct != wrong:
                        fout.write(" ".join(tokenize(correct)) + "\n")
                        n += 1
                    if n - start >= budget:
                        break
            per_source[tsv.name] = n - start
            print(f"    {tsv.name}: {n - start:,} lines", flush=True)
    return n, per_source


def validate(sp, tsv, sample=20000):
    print("\n" + "=" * 62)
    print("VALIDATION")
    print("=" * 62)

    size = sp.get_piece_size()
    word_initial = single_char = byte_pieces = 0
    for i in range(size):
        piece = sp.id_to_piece(i)
        if piece.startswith("▁"):
            word_initial += 1
            if len(piece) == 2:
                single_char += 1
        elif piece.startswith("<0x"):
            byte_pieces += 1
    print(f"\nvocab composition ({size} pieces)")
    print(f"  word-initial (▁...)   {word_initial:>6,}  {100*word_initial/size:5.1f}%")
    print(f"  continuation          {size-word_initial-byte_pieces:>6,}")
    print(f"  byte fallback         {byte_pieces:>6,}")

    print("\ncorrect vs misspelled -> pieces")
    print(f"  {'correct':16s} {'n':>3s}   {'misspelled':16s} {'n':>3s}  both whole?")
    both_whole = 0
    for good, bad in PROBES:
        g = sp.encode(good, out_type=str)
        b = sp.encode(bad, out_type=str)
        ok = len(g) == 1 and len(b) == 1
        both_whole += ok
        print(f"  {good:16s} {len(g):>3d}   {bad:16s} {len(b):>3d}  "
              f"{'yes' if ok else 'no'}")
    print(f"  -> {both_whole}/{len(PROBES)} pairs both single tokens")

    rows = []
    with tsv.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= sample * 40:
                break
            if i % 40 == 0:
                parts = line.rstrip("\n").split("\t")
                if len(parts) == 2:
                    rows.append(parts)

    def fertility(texts):
        words = pieces = unk = 0
        for t in texts:
            for w in tokenize(t):
                ids = sp.encode(w)
                words += 1
                pieces += len(ids)
                unk += sum(1 for i in ids if i == sp.unk_id())
        return pieces / max(words, 1), unk, words

    fw, unk_w, nw = fertility([r[0] for r in rows])
    fc, unk_c, nc = fertility([r[1] for r in rows])
    print(f"\nfertility (pieces per word) on {len(rows):,} sampled pairs")
    print(f"  wrong side    {fw:.3f}   unk {unk_w} / {nw:,} pieces")
    print(f"  correct side  {fc:.3f}   unk {unk_c} / {nc:,} pieces")
    print(f"  gap           {fw-fc:+.3f}  (typos cost this many extra pieces)")

    lengths = [len(sp.encode(" ".join(tokenize(r[0])))) + 1 for r in rows]
    lengths.sort()
    print(f"\nsequence length in pieces (wrong side, +1 for BOS)")
    for q in (0.5, 0.9, 0.95, 0.99, 1.0):
        print(f"  p{int(q*100):<3d} {lengths[min(int(len(lengths)*q), len(lengths)-1)]:>4d}")
    over = sum(1 for x in lengths if x > 64)
    print(f"  over 64 tokens: {over:,} / {len(lengths):,} ({100*over/len(lengths):.2f}%)")

    print("\nsample segmentations")
    for text in ["i was board yesturday",
                 "their going too the store definately",
                 "pneumoniaa is a diseaze"]:
        pieces = sp.encode(" ".join(tokenize(text)), out_type=str)
        print(f"  {text}")
        print(f"    {pieces}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=16000)
    ap.add_argument("--corpus-lines", type=int, default=4_000_000)
    ap.add_argument("--input-sentence-size", type=int, default=1_000_000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--keep-corpus", action="store_true")
    ap.add_argument("--reuse-corpus", action="store_true")
    ap.add_argument("--sources", nargs="*", default=["train.tsv", "typos.tsv"])
    args = ap.parse_args()

    corpus = DATA / "tokenizer_corpus.txt"
    if args.reuse_corpus and corpus.exists():
        print(f"reusing {corpus.name} ({corpus.stat().st_size/1e6:.0f} MB)", flush=True)
    else:
        print(f"building corpus from {args.sources} "
              f"(max {args.corpus_lines:,} lines)", flush=True)
        n, per = build_corpus([DATA / s for s in args.sources],
                              corpus, args.corpus_lines)
        print(f"  total {n:,} lines, {corpus.stat().st_size/1e6:.0f} MB", flush=True)

    print(f"\ntraining unigram: vocab={args.vocab_size} "
          f"sentences={args.input_sentence_size:,} threads={args.threads}",
          flush=True)
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(DATA / "tokenizer"),
        model_type="unigram",
        vocab_size=args.vocab_size,
        character_coverage=1.0,
        input_sentence_size=args.input_sentence_size,
        shuffle_input_sentence=True,
        max_sentence_length=8192,
        split_digits=True,
        byte_fallback=True,
        remove_extra_whitespaces=True,
        normalization_rule_name="nmt_nfkc",
        add_dummy_prefix=True,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        pad_piece="[PAD]", unk_piece="[UNK]",
        bos_piece="[CLS]", eos_piece="[SEP]",
        user_defined_symbols=["[MASK]"],
        num_threads=args.threads,
    )

    sp = spm.SentencePieceProcessor()
    sp.load(str(DATA / "tokenizer.model"))
    print(f"\ntrained: vocab={sp.get_piece_size()} "
          f"model={(DATA / 'tokenizer.model').stat().st_size/1e3:.0f} KB")

    validate(sp, DATA / "train.tsv")

    if not args.keep_corpus:
        corpus.unlink()
        print(f"\nremoved {corpus.name}")


if __name__ == "__main__":
    main()
