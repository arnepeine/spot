"""Score a trained SPOT: accuracy per field, parse rate and validity of the built output.

    python -m spot.evaluate --spot examples/invoice_line --model models/spot-invoice-line --data data/invoice_line/test.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import device, load_builder, load_manifest, parse, prompt, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spot", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--show-errors", type=int, default=5)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    man = load_manifest(args.spot)
    builder = load_builder(man)
    fields = man["fields"]
    dev = device()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(dev).eval()

    items = read_jsonl(args.data)
    preds, raw = [], []
    for i in range(0, len(items), args.batch_size):
        chunk = items[i:i + args.batch_size]
        enc = tok([prompt(man, x["text"]) for x in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=man.get("max_new_tokens", 96), do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for seq in out[:, enc["input_ids"].shape[1]:]:
            text = tok.decode(seq, skip_special_tokens=True)
            raw.append(text)
            preds.append(parse(text))

    n = len(items)
    hit = {f: 0 for f in fields}
    exact = parsed = valid = 0
    errors = []
    for it, p, r in zip(items, preds, raw):
        parsed += bool(p)
        ok_all = True
        for f in fields:
            same = p.get(f) == it["target"].get(f)
            hit[f] += same
            ok_all &= same
        exact += ok_all
        if not ok_all and len(errors) < args.show_errors:
            errors.append({"text": it["text"], "expected": it["target"], "got": r.strip()})
        ok, _ = builder.validate(builder.build(it["text"], p))
        valid += ok

    res = {f: round(hit[f] / n, 4) for f in fields}
    res.update({"all_fields": round(exact / n, 4), "parsed": round(parsed / n, 4),
                "valid": round(valid / n, 4), "n": n})
    print(json.dumps(res, indent=2))
    for e in errors:
        print("\n" + json.dumps(e, ensure_ascii=False))
    Path(args.model, "eval.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
