"""Run a SPOT on one piece of text: load, answer, build, validate, release.

    python -m spot.run --spot examples/invoice_line --model models/spot-invoice-line "3 Std Montage à 85 EUR zzgl. 19% MwSt"
"""
from __future__ import annotations

import argparse
import gc
import json
import time

from .core import device, load_builder, load_manifest, parse, prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spot", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ap.add_argument("text", nargs="+")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    man = load_manifest(args.spot)
    builder = load_builder(man)
    dev = "cpu" if args.cpu else device()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(dev).eval()
    t1 = time.perf_counter()

    for text in args.text:
        s = time.perf_counter()
        enc = tok(prompt(man, text), return_tensors="pt", add_special_tokens=False).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=man.get("max_new_tokens", 96), do_sample=False,
                                 pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        answer = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        fields = parse(answer)
        result = builder.build(text, fields)
        ok, errs = builder.validate(result)
        ms = (time.perf_counter() - s) * 1000
        print(json.dumps({"text": text, "fields": fields, "output": result, "valid": ok, "errors": errs,
                          "answer_ms": round(ms)}, indent=2, ensure_ascii=False))

    del model, tok
    gc.collect()
    print(f"load {round((t1 - t0) * 1000)} ms, device {dev}")


if __name__ == "__main__":
    main()
