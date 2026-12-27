"""Download the ONNX MiniLM embedding model from a Hugging Face mirror.

Usage (from the repository root):
    python scripts/download_embedding_model.py
    python scripts/download_embedding_model.py --endpoint https://hf-mirror.com
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)


def download(url: str, destination: Path, force: bool = False) -> None:
    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"[skip] {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (MiniRAG reproducibility project)"},
    )
    print(f"[download] {url}")
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as fh:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(destination)
    print(f"          -> {destination} ({destination.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Xenova/all-MiniLM-L6-v2")
    parser.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--model-dir", default="models/all-MiniLM-L6-v2-onnx")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    model_dir = ROOT / args.model_dir
    files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "onnx/model.onnx",
    ]
    for relative in files:
        url = f"{args.endpoint.rstrip('/')}/{args.repo}/resolve/main/{relative}"
        download(url, model_dir / relative, force=args.force)
    print("Done. Model directory:", model_dir)


if __name__ == "__main__":
    main()
