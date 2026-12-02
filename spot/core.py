"""Shared pieces for every SPOT: manifest, prompt, builder loading, compact JSON."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def load_manifest(spot_dir: str | Path) -> dict:
    spot_dir = Path(spot_dir)
    m = json.loads((spot_dir / "manifest.json").read_text())
    m["_dir"] = spot_dir
    return m


def load_builder(manifest: dict):
    """Import the SPOT's builder module. It must define build(text, fields) and validate(output)."""
    path = Path(manifest["_dir"]) / manifest.get("builder", "builder.py")
    spec = importlib.util.spec_from_file_location(f"builder_{manifest['name']}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for fn in ("build", "validate"):
        if not hasattr(mod, fn):
            raise SystemExit(f"{path} must define {fn}()")
    return mod


def prompt(manifest: dict, text: str) -> str:
    return manifest["prompt"].format(text=text)


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def parse(answer: str):
    """Model answer -> dict, or {} if it is not a JSON object. Never raises."""
    try:
        obj = json.loads(answer.strip())
        return obj if isinstance(obj, dict) else {}
    except ValueError:
        return {}


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
