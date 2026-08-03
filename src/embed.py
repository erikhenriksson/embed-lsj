#!/usr/bin/env python3
"""
Add an 'embedding' column to a CSV produced by extract.py.

    out/full.csv  -> out/full_embedded.csv
    out/split.csv -> out/split_embedded.csv

The embedding is 384 space-separated floats. Vectors are L2-normalized, so
cosine similarity between two rows is just their dot product.

Usage:
    python src/embed.py out/full.csv out/split.csv
    python src/embed.py out/split.csv --model BAAI/bge-base-en-v1.5
    python src/embed.py --fetch-only          # login node: cache the model
"""

import argparse
import csv
import sys
from pathlib import Path

MODEL = "BAAI/bge-small-en-v1.5"

csv.field_size_limit(10_000_000)


def device():
    """'cuda' covers LUMI's MI250 too -- ROCm uses the same torch API."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def embed_csv(path, model, batch_size):
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"{path}: {len(rows):,} rows", flush=True)

    vectors = model.encode(
        [row["meaning"] for row in rows],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    out_path = path.with_name(path.stem + "_embedded.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "word", "meaning", "embedding"])
        for row, vector in zip(rows, vectors):
            writer.writerow([row["id"], row["word"], row["meaning"],
                             " ".join(f"{x:.5f}" for x in vector)])

    print(f"  -> {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csvs", nargs="*", default=["out/full.csv", "out/split.csv"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--fetch-only", action="store_true",
                        help="download the model into the HF cache and exit")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    if args.fetch_only:
        SentenceTransformer(args.model, device="cpu")
        print(f"cached {args.model}")
        return

    print(f"{args.model} on {device()}", flush=True)
    model = SentenceTransformer(args.model, device=device())

    for path in args.csvs:
        embed_csv(path, model, args.batch_size)


if __name__ == "__main__":
    main()
