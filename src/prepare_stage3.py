"""Prepare Stage 3 training data by merging and splitting fables.

Merges annotated authentic fables and generated synthetic fables into a single
dataset, shuffles, and splits into train/val sets.

Input:
    data/stage3/fables_annotated.jsonl
    data/stage3/fables_generated.jsonl

Output:
    data/stage3/train.jsonl
    data/stage3/val.jsonl

Usage:
    python -u -m src.prepare_stage3 [--val-ratio 0.05] [--seed 42]
"""

import argparse
import json
import random
from pathlib import Path


ANNOTATED_PATH = Path("data/stage3/fables_annotated.jsonl")
GENERATED_PATH = Path("data/stage3/fables_generated.jsonl")
OUTPUT_DIR = Path("data/stage3")


def load_jsonl(path: Path) -> list[dict]:
    """Load all entries from a JSONL file."""
    entries = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
    return entries


def normalize_entry(entry: dict) -> dict:
    """Keep only the fields needed for training."""
    return {
        "titre": entry["titre"],
        "texte": entry["texte"],
        "morale": entry.get("morale", ""),
        "intention": entry.get("intention", ""),
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare Stage 3 train/val split")
    parser.add_argument("--val-ratio", type=float, default=0.05,
                        help="Fraction of data to use for validation (default: 0.05)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for shuffling (default: 42)")
    args = parser.parse_args()

    # Load data
    annotated = load_jsonl(ANNOTATED_PATH)
    generated = load_jsonl(GENERATED_PATH)
    print(f"Loaded {len(annotated)} annotated fables from {ANNOTATED_PATH}")
    print(f"Loaded {len(generated)} generated fables from {GENERATED_PATH}")

    # Merge and normalize
    all_fables = [normalize_entry(e) for e in annotated + generated]

    # Filter out entries with empty texte
    all_fables = [f for f in all_fables if f["texte"].strip()]
    print(f"Total after filtering: {len(all_fables)}")

    # Shuffle
    random.seed(args.seed)
    random.shuffle(all_fables)

    # Split
    n_val = max(1, int(len(all_fables) * args.val_ratio))
    val_set = all_fables[:n_val]
    train_set = all_fables[n_val:]

    # Write outputs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = OUTPUT_DIR / "train.jsonl"
    val_path = OUTPUT_DIR / "val.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for entry in train_set:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for entry in val_set:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\nTrain: {len(train_set)} fables → {train_path}")
    print(f"Val:   {len(val_set)} fables → {val_path}")


if __name__ == "__main__":
    main()
