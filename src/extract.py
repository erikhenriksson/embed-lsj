#!/usr/bin/env python3
"""
Read the LSJ TEI XML and write the English translations to two CSVs.

    out/full.csv    one row per Greek word, all its meanings joined
    out/split.csv   one row per individual meaning

Both have the same columns: id, word, meaning
The id is the LSJ entry id (e.g. n65097), so any row can be looked back up in
the dictionary.

Usage:
    python src/extract.py
"""

import csv
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

# LSJ's English translations live in <tr> elements. Inside a <tr> these tags
# hold Greek text, citations or morphology, so their contents are dropped.
SKIP = {"bibl", "cit", "quote", "foreign", "etym", "pron", "date", "abbr",
        "orth", "itype", "gen", "gramGrp", "number", "per", "tns", "mood",
        "case", "pb", "ref"}

GREEK = re.compile(r"[Ͱ-Ͽἀ-῿]")
LATIN = re.compile(r"[A-Za-z]")


def text_of(element):
    """All English text inside an element, skipping the tags listed in SKIP."""
    parts = [element.text or ""]
    for child in element:
        if child.tag not in SKIP:
            parts.append(text_of(child))
        parts.append(child.tail or "")
    return "".join(parts)


def clean(text):
    """Normalize whitespace and strip LSJ's trailing punctuation."""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip(" ,;:.·—–-").strip()


def meanings_of(entry):
    """The English meanings of one dictionary entry, in order, deduplicated.

    LSJ separates alternative wordings of a meaning with commas and semicolons
    ("shut off, cut off"), so each <tr> is split on those.
    """
    meanings = []
    for tr in entry.iter("tr"):
        for piece in re.split(r"[,;]", text_of(tr)):
            piece = clean(piece)
            # Keep only real English: no empties, no leftover Greek.
            if len(piece) > 1 and LATIN.search(piece) and not GREEK.search(piece):
                meanings.append(piece)

    seen, unique = set(), []
    for meaning in meanings:
        if meaning.lower() not in seen:
            seen.add(meaning.lower())
            unique.append(meaning)
    return unique


def main(raw_dir="data/raw/LSJ_GreekUnicode", out_dir="out"):
    files = sorted(Path(raw_dir).glob("grc.lsj.perseus-eng*.xml"),
                   key=lambda p: int(re.search(r"eng(\d+)", p.name).group(1)))
    if not files:
        sys.exit(f"No LSJ XML in {raw_dir}/ -- see the README for the clone command.")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_words = n_meanings = 0

    with open(out / "full.csv", "w", newline="", encoding="utf-8") as f1, \
         open(out / "split.csv", "w", newline="", encoding="utf-8") as f2:
        full, split = csv.writer(f1), csv.writer(f2)
        full.writerow(["id", "word", "meaning"])
        split.writerow(["id", "word", "meaning"])

        for path in files:
            for entry in ET.parse(path).getroot().iter("entryFree"):
                meanings = meanings_of(entry)
                if not meanings:
                    continue

                word_id = entry.get("id", "")
                word = clean(entry.get("key", ""))

                full.writerow([word_id, word, "; ".join(meanings)])
                for meaning in meanings:
                    split.writerow([word_id, word, meaning])

                n_words += 1
                n_meanings += len(meanings)
            print(f"  {path.name:<28} {n_words:>7,} words", flush=True)

    print(f"\nout/full.csv   {n_words:,} rows (one per word)")
    print(f"out/split.csv  {n_meanings:,} rows (one per meaning)")


if __name__ == "__main__":
    main(*sys.argv[1:])
