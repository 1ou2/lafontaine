"""Script to train the BPE tokenizer from raw text files."""

import argparse
from .tokenizer import FabulisteTokenizer


def main():
    parser = argparse.ArgumentParser(description="Train the BPE tokenizer")
    parser.add_argument(
        "--files", type=str, nargs="+", required=True,
        help="Text files to train the tokenizer on",
    )
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--output", type=str, default="tokenizer")
    args = parser.parse_args()

    print(f"Training tokenizer on {len(args.files)} file(s)...")
    tokenizer = FabulisteTokenizer.train(
        files=args.files,
        vocab_size=args.vocab_size,
        output_path=args.output,
    )
    print(f"Tokenizer saved to {args.output}/ (vocab size: {tokenizer.vocab_size})")


if __name__ == "__main__":
    main()
