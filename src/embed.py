#!/usr/bin/env python3
"""
Add an 'embedding' column to a CSV produced by extract.py.

    out/full.csv  -> out/full_embedded.csv
    out/split.csv -> out/split_embedded.csv

The embedding is 384 space-separated floats. Vectors are L2-normalized, so
cosine similarity between two rows is just their dot product.

Needs only torch + transformers -- both are in the LUMI pytorch module.

The model is downloaded once into models/ and then loaded from that folder, so
the compute node never needs network access or a HuggingFace cache.

Usage:
    python src/embed.py --download            # login node, once
    python src/embed.py out/full.csv out/split.csv
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "BAAI/bge-small-en-v1.5"   # what to download
MODEL_DIR = "models/bge-small-en-v1.5"  # where it lives afterwards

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
    # Printed once torch and transformers are in: their first import inside the
    # LUMI container is slow, and this marks where a hang actually happened.
    print("imports done", flush=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("csvs", nargs="*", default=["out/full.csv", "out/split.csv"])
    parser.add_argument("--model", default=MODEL_DIR)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--download", action="store_true",
                        help=f"download {MODEL_ID} into {MODEL_DIR} and exit")
    args = parser.parse_args()

    if args.download:
        from huggingface_hub import snapshot_download

        snapshot_download(MODEL_ID, local_dir=MODEL_DIR)
        print(f"\ndownloaded {MODEL_ID} -> {MODEL_DIR}/")
        return

    # Check the inputs before loading the model, so mistakes surface instantly.
    if not Path(args.model).is_dir():
        sys.exit(f"\nNo model at {args.model}/\n"
                 f"On a login node, run:  python src/embed.py --download\n")

    missing = [p for p in args.csvs if not Path(p).is_file()]
    if missing:
        sys.exit(f"\nMissing input: {', '.join(missing)}\n"
                 f"Run:  python src/extract.py\n"
                 f"(which first needs data/raw/LSJ_GreekUnicode -- see the README)\n")

    device = pick_device()
    print(f"{args.model} on {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    if device == "cuda":
        model = model.half()

    for path in args.csvs:
        embed_csv(path, tokenizer, model, device, args.batch_size)


if __name__ == "__main__":
    main()
