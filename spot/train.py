"""Train a SPOT: supervised fine-tuning of a small causal LM on (text, compact target) pairs.

    python -m spot.train --spot examples/invoice_line --data data/invoice_line/train.jsonl --out models/spot-invoice-line
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from .core import device, dumps, load_manifest, prompt, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spot", required=True, help="folder with manifest.json and builder.py")
    ap.add_argument("--data", required=True, help="JSONL with {text, target} per line")
    ap.add_argument("--out", required=True, help="where to save the trained model")
    ap.add_argument("--base", default=None, help="base model (default: manifest base_model)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    man = load_manifest(args.spot)
    base = args.base or man["base_model"]
    dev = device()
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32).to(dev)
    n_params = sum(p.numel() for p in model.parameters())

    items = read_jsonl(args.data)
    seqs = []
    for it in items:
        p = tok(prompt(man, it["text"]), add_special_tokens=False)["input_ids"]
        t = tok(" " + dumps(it["target"]), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        seqs.append((p + t, [-100] * len(p) + t))  # loss on the target only

    bs = args.batch_size
    steps = math.ceil(len(seqs) / bs) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    rng = random.Random(args.seed)
    print(f"{man['name']}: {len(seqs)} examples, {steps} steps, base {base} ({n_params / 1e6:.0f}M), device {dev}")

    model.train()
    t0, step, log = time.time(), 0, []
    for _ in range(args.epochs):
        # bucket by length so batches carry little padding, then shuffle the buckets
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + rng.random() * 6)
        batches = [order[i:i + bs] for i in range(0, len(order), bs)]
        rng.shuffle(batches)
        for b in batches:
            L = max(len(seqs[i][0]) for i in b)
            ids = torch.full((len(b), L), tok.pad_token_id)
            lab = torch.full((len(b), L), -100)
            att = torch.zeros((len(b), L), dtype=torch.long)
            for j, i in enumerate(b):
                x, y = seqs[i]
                ids[j, :len(x)] = torch.tensor(x)
                lab[j, :len(y)] = torch.tensor(y)
                att[j, :len(x)] = 1
            loss = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == steps:
                log.append([step, round(loss.item(), 4)])
                print(f"  step {step}/{steps}  loss {loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    info = {k: v for k, v in man.items() if not k.startswith("_")}
    info.update({"base_model": base, "params": n_params, "train_examples": len(seqs), "steps": steps,
                 "train_minutes": round((time.time() - t0) / 60, 1), "loss_log": log})
    (out / "spot.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"saved to {out} after {info['train_minutes']} min")


if __name__ == "__main__":
    main()
