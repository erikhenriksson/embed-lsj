#!/usr/bin/env python3
"""
Add an 'embedding' column to a CSV produced by extract.py.

    out/full.csv  -> out/full_embedded.csv
    out/split.csv -> out/split_embedded.csv

The embedding is 384 space-separated floats. Vectors are L2-normalized, so
cosine similarity between two rows is just their dot product.

Needs only torch + transformers -- both are in the LUMI pytorch module.

Usage:
    python src/embed.py out/full.csv out/split.csv
    python src/embed.py --fetch-only          # login node: cache the model
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "BAAI/bge-small-en-v1.5"

csv.field_size_limit(10_000_000)


def pick_device():
    """'cuda' covers LUMI's MI250 too -- ROCm uses the same torch API."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def encode(texts, tokenizer, model, device):
    """Embed a batch of strings. BGE models use the CLS token as the vector."""
    batch = tokenizer(texts, padding=True, truncation=True, max_length=512,
                      return_tensors="pt").to(device)
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    return torch.nn.functional.normalize(hidden[:, 0], dim=-1).float().cpu()


def embed_csv(path, tokenizer, model, device, batch_size):
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    out_path = path.with_name(path.stem + "_embedded.csv")
    print(f"{path} -> {out_path}  ({len(rows):,} rows)", flush=True)
    start = time.time()

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "word", "meaning", "embedding"])

        for i in range(0, len(rows), batch_size):
            chunk = rows[i:i + batch_size]
            vectors = encode([r["meaning"] for r in chunk], tokenizer, model, device)

            for row, vector in zip(chunk, vectors):
                writer.writerow([row["id"], row["word"], row["meaning"],
                                 " ".join(f"{x:.5f}" for x in vector.tolist())])

            done = i + len(chunk)
            if done % (batch_size * 50) == 0 or done == len(rows):
                rate = done / (time.time() - start)
                print(f"  {done:>8,} / {len(rows):,}  {rate:,.0f} rows/s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csvs", nargs="*", default=["out/full.csv", "out/split.csv"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--fetch-only", action="store_true",
                        help="download the model into the HF cache and exit")
    args = parser.parse_args()

    cache = os.environ.get("HF_HOME", "~/.cache/huggingface")

    if args.fetch_only:
        os.environ.pop("HF_HUB_OFFLINE", None)
        AutoTokenizer.from_pretrained(args.model)
        AutoModel.from_pretrained(args.model)
        print(f"cached {args.model} in {cache}")
        return

    device = pick_device()
    print(f"{args.model} on {device}", flush=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModel.from_pretrained(args.model).to(device).eval()
    except OSError:
        sys.exit(f"\n{args.model} is not cached in {cache}.\n"
                 f"On a login node, with the SAME HF_HOME set, run:\n"
                 f"    export HF_HOME={cache}\n"
                 f"    python src/embed.py --fetch-only\n")

    if device == "cuda":
        model = model.half()

    for path in args.csvs:
        embed_csv(path, tokenizer, model, device, args.batch_size)


if __name__ == "__main__":
    main()
