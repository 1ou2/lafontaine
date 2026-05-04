"""Download datasets for all training stages."""

import argparse
import os
from pathlib import Path


def download_stage1(output_dir: str, fineweb2_docs: int = 20_000_000):
    """Download pre-training data: FineWeb2 FR + Gutenberg FR."""
    from datasets import load_dataset

    out = Path(output_dir) / "stage1"
    out.mkdir(parents=True, exist_ok=True)

    # FineWeb2 FR (streaming to avoid downloading the full dataset)
    print(f"Downloading FineWeb2 FR ({fineweb2_docs:,} documents)...")
    fineweb_path = out / "fineweb2_fr.txt"
    if not fineweb_path.exists():
        ds = load_dataset(
            "HuggingFaceFW/fineweb-2", name="fra_Latn", split="train", streaming=True
        )
        with open(fineweb_path, "w", encoding="utf-8") as f:
            for i, example in enumerate(ds):
                if i >= fineweb2_docs:
                    break
                text = example["text"].strip()
                if text:
                    f.write(text + "\n\n")
                if (i + 1) % 100_000 == 0:
                    print(f"  FineWeb2: {i + 1:,} / {fineweb2_docs:,}")
        print(f"  Saved to {fineweb_path}")
    else:
        print(f"  {fineweb_path} already exists, skipping.")

    # Gutenberg FR
    print("Downloading Project Gutenberg FR...")
    gutenberg_path = out / "gutenberg_fr.txt"
    if not gutenberg_path.exists():
        ds = load_dataset("manu/project_gutenberg", split="fr", streaming=True)
        count = 0
        with open(gutenberg_path, "w", encoding="utf-8") as f:
            for example in ds:
                text = example["text"].strip()
                if text:
                    f.write(text + "\n\n")
                    count += 1
        print(f"  Saved {count:,} documents to {gutenberg_path}")
    else:
        print(f"  {gutenberg_path} already exists, skipping.")


def download_stage2(output_dir: str):
    """Download continued pre-training data: Wikisource FR (literary French)."""
    from datasets import load_dataset

    out = Path(output_dir) / "stage2"
    out.mkdir(parents=True, exist_ok=True)

    # Wikisource FR
    print("Downloading Wikisource FR...")
    wikisource_path = out / "wikisource_fr.txt"
    if not wikisource_path.exists():
        ds = load_dataset("manu/wikisource_fr", split="train", streaming=True)
        count = 0
        with open(wikisource_path, "w", encoding="utf-8") as f:
            for example in ds:
                text = example["text"].strip()
                if text:
                    f.write(text + "\n\n")
                    count += 1
                if count % 100_000 == 0 and count > 0:
                    print(f"  Wikisource: {count:,} documents")
        print(f"  Saved {count:,} documents to {wikisource_path}")
    else:
        print(f"  {wikisource_path} already exists, skipping.")


def download_stage3(output_dir: str):
    """Download fine-tuning data: La Fontaine fables from Wikisource/Gutenberg."""
    import json

    out = Path(output_dir) / "stage3"
    out.mkdir(parents=True, exist_ok=True)

    fables_path = out / "fables.jsonl"
    if fables_path.exists():
        print(f"  {fables_path} already exists, skipping.")
        return

    # The fables of La Fontaine from Gutenberg
    print("Downloading La Fontaine fables from Project Gutenberg...")
    from datasets import load_dataset

    ds = load_dataset("manu/project_gutenberg", split="fr", streaming=True)
    lafontaine_texts = []
    for example in ds:
        title = example.get("title", "").lower()
        author = example.get("author", "").lower()
        if "la fontaine" in author and "fable" in title:
            lafontaine_texts.append(example["text"])

    if lafontaine_texts:
        print(f"  Found {len(lafontaine_texts)} La Fontaine text(s). Saving raw text.")
        raw_path = out / "lafontaine_raw.txt"
        with open(raw_path, "w", encoding="utf-8") as f:
            for text in lafontaine_texts:
                f.write(text + "\n\n")
        print(f"  Saved to {raw_path}")
        print(
            "  NOTE: You need to manually parse this into fables.jsonl format:"
        )
        print(
            '  {"titre": "...", "fable": "...", "morale": "...", "intention": "..."}'
        )
    else:
        print("  No La Fontaine fables found in Gutenberg. You'll need to prepare")
        print(f"  {fables_path} manually from Wikisource or other sources.")

    # Create an empty placeholder if no JSONL was produced
    if not fables_path.exists():
        fables_path.touch()
        print(f"  Created empty {fables_path} (to be populated).")


def main():
    parser = argparse.ArgumentParser(description="Download training datasets")
    parser.add_argument(
        "--output-dir", type=str, default="data",
        help="Base directory for downloaded data",
    )
    parser.add_argument(
        "--stages", type=str, default="1,3",
        help="Comma-separated stages to download (1, 2, 3).",
    )
    parser.add_argument(
        "--fineweb2-docs", type=int, default=20_000_000,
        help="Number of FineWeb2 documents to download (default: 20M)",
    )
    args = parser.parse_args()

    stages = [int(s) for s in args.stages.split(",")]

    if 1 in stages:
        download_stage1(args.output_dir, args.fineweb2_docs)

    if 2 in stages:
        download_stage2(args.output_dir)

    if 3 in stages:
        download_stage3(args.output_dir)

    print("\nDone. Next steps:")
    print("  1. python3 -m src.train_tokenizer --files data/stage1/*.txt")
    print("  2. python3 -m src.prepare_data --input-files data/stage1/*.txt --output-dir data/pretrain")
    print("  3. python3 -m src.train --stage 1 --data-dir data/pretrain --gpus 0,1,2")


if __name__ == "__main__":
    main()
