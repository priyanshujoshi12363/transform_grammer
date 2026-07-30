import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import IGNORE_INDEX, LengthBucketSampler, TagDataset, collate
from src.model import Tagger

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


PRECISION = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def autocast_ctx(precision):
    dtype = PRECISION[precision]
    if dtype is None:
        return torch.autocast("cuda", enabled=False)
    return torch.autocast("cuda", dtype=dtype)


def lr_at(step, total, warmup, peak, floor_ratio=0.05):
    if step < warmup:
        return peak * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    progress = min(progress, 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (floor_ratio + (1 - floor_ratio) * cosine)


def compute_loss(detect_logits, correct_logits, batch, correct_weight):
    det = F.cross_entropy(
        detect_logits.reshape(-1, detect_logits.size(-1)),
        batch["detect"].reshape(-1), ignore_index=IGNORE_INDEX)
    cor = F.cross_entropy(
        correct_logits.reshape(-1, correct_logits.size(-1)),
        batch["tags"].reshape(-1), ignore_index=IGNORE_INDEX)
    return det + correct_weight * cor, det.detach(), cor.detach()


@torch.no_grad()
def evaluate(model, loader, device, correct_weight, precision="fp32", max_batches=200):
    model.eval()
    totals = {"loss": 0.0, "det": 0.0, "cor": 0.0}
    det_right = det_total = cor_right = cor_total = 0
    edit_right = edit_total = 0
    seen = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with autocast_ctx(precision):
            dl, cl = model(batch["input_ids"], batch["attention_mask"])
            loss, det, cor = compute_loss(dl, cl, batch, correct_weight)
        totals["loss"] += loss.item()
        totals["det"] += det.item()
        totals["cor"] += cor.item()
        seen += 1

        mask = batch["detect"] != IGNORE_INDEX
        pred = dl.argmax(-1)
        det_right += ((pred == batch["detect"]) & mask).sum().item()
        det_total += mask.sum().item()

        tmask = batch["tags"] != IGNORE_INDEX
        tpred = cl.argmax(-1)
        cor_right += ((tpred == batch["tags"]) & tmask).sum().item()
        cor_total += tmask.sum().item()

        emask = tmask & (batch["detect"] == 1)
        edit_right += ((tpred == batch["tags"]) & emask).sum().item()
        edit_total += emask.sum().item()

    model.train()
    return {
        "loss": totals["loss"] / max(seen, 1),
        "det_loss": totals["det"] / max(seen, 1),
        "cor_loss": totals["cor"] / max(seen, 1),
        "detect_acc": det_right / max(det_total, 1),
        "tag_acc": cor_right / max(cor_total, 1),
        "edit_tag_acc": edit_right / max(edit_total, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--precision", default="fp32", choices=list(PRECISION),
                    help="fp32 is 3.5x faster than fp16 on TU116 (no tensor cores)")
    ap.add_argument("--correct-weight", type=float, default=2.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--out", default=str(ROOT / "checkpoints"))
    ap.add_argument("--overfit", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    processed = DATA / "processed"
    vocab = json.loads((DATA / "tag_vocab.json").read_text())
    train_ds = TagDataset(processed, "train")
    dev_ds = TagDataset(processed, "dev")
    meta = train_ds.meta

    if args.overfit:
        train_ds = torch.utils.data.Subset(train_ds, list(range(args.overfit)))
        train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, args.overfit),
                                  shuffle=True, collate_fn=collate)
    else:
        sampler = LengthBucketSampler(train_ds, args.batch_size, shuffle=True)
        train_loader = DataLoader(train_ds, batch_sampler=sampler,
                                  collate_fn=collate, num_workers=0,
                                  pin_memory=True)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate)

    model = Tagger(vocab_size=meta["vocab_size"],
                   n_tags=vocab["n_tags"],
                   max_seq_len=meta["max_len"]).to(device)

    report = model.param_report()
    print(f"device {device}  {torch.cuda.get_device_name(0) if device.type=='cuda' else ''}")
    print(f"params {model.n_params()/1e6:.2f}M  fp16 {model.n_params()*2/1e6:.1f} MB")
    for k, v in report.items():
        print(f"  {k:14s} {v/1e6:6.3f}M")
    print(f"train examples {len(train_ds):,}  dev {len(dev_ds):,}")

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.ndim <= 1 or "norm" in name or "embed" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.98), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.precision == "fp16"))
    print(f"precision {args.precision}")

    steps_per_epoch = max(len(train_loader) // args.grad_accum, 1)
    total_steps = args.max_steps or steps_per_epoch * args.epochs

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    start_epoch = 0
    best = float("inf")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"]
        start_epoch = ckpt["epoch"]
        best = ckpt.get("best", best)
        print(f"resumed from {args.resume} at step {start_step}")

    def save(path, step, epoch):
        torch.save({"model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "step": step, "epoch": epoch, "best": best,
                    "n_tags": vocab["n_tags"],
                    "vocab_size": meta["vocab_size"]}, path)

    step = start_step
    model.train()
    t0 = time.time()
    run_loss = run_det = run_cor = 0.0
    micro = 0
    tokens = 0

    for epoch in range(start_epoch, args.epochs):
        if not args.overfit:
            train_loader.batch_sampler.set_epoch(epoch)
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            tokens += int(batch["attention_mask"].sum().item())

            with autocast_ctx(args.precision):
                dl, cl = model(batch["input_ids"], batch["attention_mask"])
                loss, det, cor = compute_loss(dl, cl, batch, args.correct_weight)

            scaler.scale(loss / args.grad_accum).backward()
            run_loss += loss.item()
            run_det += det.item()
            run_cor += cor.item()
            micro += 1

            if micro % args.grad_accum:
                continue

            lr = lr_at(step + 1, total_steps, args.warmup, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0:
                n = args.log_every * args.grad_accum
                dt = time.time() - t0
                print(f"step {step:>7}/{total_steps} "
                      f"loss {run_loss/n:.4f} det {run_det/n:.4f} cor {run_cor/n:.4f} "
                      f"lr {lr:.2e} gn {grad_norm:.2f} "
                      f"{tokens/dt/1000:.1f}k tok/s "
                      f"mem {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
                run_loss = run_det = run_cor = 0.0
                tokens = 0
                t0 = time.time()

            if step % args.eval_every == 0:
                metrics = evaluate(model, dev_loader, device, args.correct_weight,
                                   args.precision)
                print(f"  eval step {step}: " +
                      " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)
                if metrics["loss"] < best:
                    best = metrics["loss"]
                    save(out_dir / "best.pt", step, epoch)
                    print(f"  new best {best:.4f}", flush=True)

            if step % args.save_every == 0:
                save(out_dir / "last.pt", step, epoch)

            if args.max_steps and step >= args.max_steps:
                save(out_dir / "last.pt", step, epoch)
                print("reached max steps")
                return

    save(out_dir / "last.pt", step, args.epochs)
    metrics = evaluate(model, dev_loader, device, args.correct_weight, args.precision)
    print("final: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
