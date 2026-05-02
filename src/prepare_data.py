"""Script to prepare pre-training data (tokenize text into binary shards)."""

import argparse
from pathlib import Path

from .tokenizer import FabulisteTokenizer
from .dataloader import prepare_pretrain_data


def main():
    parser = argparse.ArgumentParser(description="Prepare pre-training data")
    parser.add_argument(
        "--input-files", type=str, nargs="+", required=True,
        help="Raw .txt files to tokenize",
    )
    parser.add_argument("--tokenizer-path", type=str, default="tokenizer")
    parser.add_argument("--output-dir", type=str, default="data/pretrain")
    parser.add_argument(
        "--shard-size", type=int, default=100_000_000,
        help="Tokens per shard (default: 100M)",
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.02,
        help="Fraction of data to reserve for validation (default: 0.02)",
    )
    args = parser.parse_args()

    tokenizer = FabulisteTokenizer(args.tokenizer_path)

    # Train split
    train_dir = str(Path(args.output_dir) / "train")
    val_dir = str(Path(args.output_dir) / "val")

    print(f"Tokenizing {len(args.input_files)} file(s)...")
    print(f"  Train → {train_dir}/")
    print(f"  Val   → {val_dir}/ (ratio={args.val_ratio})")
    prepare_pretrain_data(
        input_files=args.input_files,
        tokenizer=tokenizer,
        output_dir=train_dir,
        val_output_dir=val_dir,
        val_ratio=args.val_ratio,
        shard_size=args.shard_size,
    )
    print("Done.")


if __name__ == "__main__":
    main()
