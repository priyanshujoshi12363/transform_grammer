"""Download the corpora into data/raw/.

    python scripts/download_data.py              # 3 C4-200M shards (~5.5M pairs)
    python scripts/download_data.py --shards 10  # all 18.3M available pairs

Two gotchas this script exists to work around:

* liweili/c4_200m ships as one 14.9 GB zip plus a legacy loader script that
  `datasets` >= 4 refuses to run. We pull from HuggingFace's auto-converted
  parquet branch (`refs/convert/parquet`) instead, which is sharded -- so we can
  take 3 x 371 MB rather than 15 GB. Each shard is ~1.83M pairs.

* bea2019st/wi_locness is also a legacy script and has NO parquet branch, so we
  fetch the original tarball from the Cambridge BEA-2019 site.

LICENCE: W&I+LOCNESS and FCE are NON-COMMERCIAL only -- use them for evaluation,
not for training shipped weights. C4-200M derives from C4 (ODC-BY).
"""

import argparse
import io
import json
import shutil
import tarfile
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

C4_REPO = "liweili/c4_200m"
C4_REVISION = "refs/convert/parquet"
C4_SHARD = "default/partial-train/{:04d}.parquet"
C4_SHARDS_AVAILABLE = 10
ROWS_PER_SHARD = 1_828_000

BEA_TARBALLS = {
    "wi_locness": "https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz",
    "fce": "https://www.cl.cam.ac.uk/research/nl/bea2019st/data/fce_v2.1.bea19.tar.gz",
}


def human(n: float) -> str:
    return f"{n / 1e6:.1f} MB" if n < 1e9 else f"{n / 1e9:.2f} GB"


def download_c4_200m(shards: int) -> None:
    from huggingface_hub import hf_hub_download

    out = RAW / "c4_200m"
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n[c4_200m] {shards} shard(s) ~= {shards * ROWS_PER_SHARD:,} pairs",
          flush=True)

    for i in range(shards):
        target = out / f"{i:04d}.parquet"
        if target.exists():
            print(f"  [{i+1}/{shards}] {target.name} present, skip", flush=True)
            continue
        print(f"  [{i+1}/{shards}] downloading shard {i} ...", flush=True)
        path = hf_hub_download(C4_REPO, C4_SHARD.format(i), repo_type="dataset",
                               revision=C4_REVISION)
        shutil.move(path, target)   # move, not copy: don't keep 2 copies
        print(f"       -> {target.name} ({human(target.stat().st_size)})", flush=True)


def download_jfleg() -> None:
    from datasets import load_dataset

    out = RAW / "jfleg"
    out.mkdir(parents=True, exist_ok=True)
    print("\n[jfleg] eval set", flush=True)
    for split in ("validation", "test"):
        ds = load_dataset("jhu-clsp/jfleg", split=split)
        target = out / f"{split}.jsonl"
        with target.open("w", encoding="utf-8") as f:
            for ex in ds:
                f.write(json.dumps({"sentence": ex["sentence"],
                                    "corrections": ex["corrections"]}) + "\n")
        print(f"  {split}: {len(ds):,} rows", flush=True)


def download_bea_tarball(name: str, url: str) -> None:
    import requests

    out = RAW / name
    if out.exists() and any(out.iterdir()):
        print(f"\n[{name}] present, skip", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n[{name}] fetching ...", flush=True)
    resp = requests.get(url, timeout=600)
    resp.raise_for_status()
    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tar:
        tar.extractall(out)
    n = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"  {human(len(resp.content))} -> {n} files", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=3,
                    help=f"1..{C4_SHARDS_AVAILABLE}, {ROWS_PER_SHARD:,} pairs each")
    ap.add_argument("--skip", nargs="*", default=[],
                    choices=["c4", "jfleg", "wi_locness", "fce"])
    args = ap.parse_args()

    if not 1 <= args.shards <= C4_SHARDS_AVAILABLE:
        raise SystemExit(f"--shards must be 1..{C4_SHARDS_AVAILABLE}")

    RAW.mkdir(parents=True, exist_ok=True)
    if "c4" not in args.skip:
        download_c4_200m(args.shards)
    if "jfleg" not in args.skip:
        download_jfleg()
    for name, url in BEA_TARBALLS.items():
        if name not in args.skip:
            download_bea_tarball(name, url)

    print("\n--- summary ---", flush=True)
    for p in sorted(RAW.iterdir()):
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        print(f"  {p.name:15s} {human(size):>10s}")


if __name__ == "__main__":
    main()
