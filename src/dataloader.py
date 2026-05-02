"""Data loading utilities for pre-training and fine-tuning."""

import os
import json
import random
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import numpy as np

from .tokenizer import FabulisteTokenizer
from .config import ModelConfig


class PretrainDataset(Dataset):
    """Memory-mapped dataset for pre-training from tokenized binary files.

    Expects data as .bin files of uint16 token ids (numpy memmap format).
    Use `prepare_pretrain_data()` to create these files from raw text.
    """

    def __init__(self, data_dir: str, max_seq_len: int):
        self.max_seq_len = max_seq_len
        self.data_files = sorted(Path(data_dir).glob("*.bin"))
        if not self.data_files:
            raise FileNotFoundError(f"No .bin files found in {data_dir}")

        # Load all shards as memory-mapped arrays
        self.shards = []
        self.shard_lengths = []
        for f in self.data_files:
            mmap = np.memmap(f, dtype=np.uint16, mode="r")
            self.shards.append(mmap)
            self.shard_lengths.append(len(mmap))

        self.total_tokens = sum(self.shard_lengths)
        # Number of sequences we can form (consecutive, non-overlapping)
        self.n_sequences = self.total_tokens // (max_seq_len + 1)

    def __len__(self) -> int:
        return self.n_sequences

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # Find which shard and offset this index maps to
        token_offset = idx * (self.max_seq_len + 1)
        cumulative = 0
        for shard, length in zip(self.shards, self.shard_lengths):
            if cumulative + length > token_offset:
                local_offset = token_offset - cumulative
                # Handle cross-shard boundary
                remaining = length - local_offset
                if remaining >= self.max_seq_len + 1:
                    chunk = np.array(shard[local_offset : local_offset + self.max_seq_len + 1])
                else:
                    # Wrap around: take what's available plus beginning of same shard
                    chunk = np.concatenate([
                        np.array(shard[local_offset:]),
                        np.array(shard[: self.max_seq_len + 1 - remaining]),
                    ])
                break
            cumulative += length

        tokens = torch.from_numpy(chunk.astype(np.int64))
        return {
            "input_ids": tokens[:-1],
            "labels": tokens[1:],
        }


class FableDataset(Dataset):
    """Dataset for fine-tuning on structured fables (Stage 3).

    Expects a JSONL file with fields: titre, fable, morale, intention (optional).
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: FabulisteTokenizer,
        max_seq_len: int,
        intention_prob: float = 0.5,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.intention_prob = intention_prob
        self.examples = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.examples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ex = self.examples[idx]
        titre = ex["titre"]
        fable = ex["fable"]
        morale = ex["morale"]
        intention = ex.get("intention")

        # Randomly include/exclude intention during training
        use_intention = intention and random.random() < self.intention_prob

        tokens = self.tokenizer.encode_fable(
            titre=titre,
            fable=fable,
            morale=morale,
            intention=intention if use_intention else None,
        )

        # Truncate if needed
        if len(tokens) > self.max_seq_len + 1:
            tokens = tokens[: self.max_seq_len + 1]

        # Pad if needed
        pad_id = self.tokenizer.pad_id
        attention_len = len(tokens)
        if len(tokens) < self.max_seq_len + 1:
            tokens = tokens + [pad_id] * (self.max_seq_len + 1 - len(tokens))

        tokens = torch.tensor(tokens, dtype=torch.long)
        labels = tokens[1:].clone()
        input_ids = tokens[:-1]

        # Mask padding in labels
        labels[labels == pad_id] = -100

        return {
            "input_ids": input_ids,
            "labels": labels,
        }


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 42,
) -> DataLoader:
    """Create a DataLoader with optional distributed sampling."""
    sampler = None
    shuffle = True

    if distributed:
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed
        )
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )


def prepare_pretrain_data(
    input_files: list[str],
    tokenizer: FabulisteTokenizer,
    output_dir: str,
    val_output_dir: str | None = None,
    val_ratio: float = 0.02,
    shard_size: int = 100_000_000,
    batch_size: int = 10_000,
):
    """Tokenize raw text files into binary shards for pre-training.

    Uses batch encoding (parallel via HuggingFace tokenizers Rust backend)
    for significant speedup on multi-core machines.

    Args:
        input_files: list of .txt file paths
        tokenizer: trained tokenizer
        output_dir: directory to write train .bin shards
        val_output_dir: directory to write val .bin shards (None = no split)
        val_ratio: fraction of lines to route to validation
        shard_size: number of tokens per shard
        batch_size: number of lines to encode in one batch
    """
    import hashlib
    import time as _time

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    val_path = None
    if val_output_dir:
        val_path = Path(val_output_dir)
        val_path.mkdir(parents=True, exist_ok=True)

    # Threshold for val routing (deterministic via hash)
    val_threshold = int(val_ratio * 0xFFFFFFFF)
    eos_id = tokenizer.eos_id

    # Train buffers
    train_shard_idx = 0
    train_buffer = np.empty(shard_size, dtype=np.uint16)
    train_pos = 0

    # Val buffers
    val_shard_idx = 0
    val_buffer = np.empty(shard_size, dtype=np.uint16) if val_path else None
    val_pos = 0

    total_train_tokens = 0
    total_val_tokens = 0
    total_lines = 0

    def flush_train():
        nonlocal train_shard_idx, train_pos, total_train_tokens
        if train_pos > 0:
            shard_file = output_path / f"shard_{train_shard_idx:05d}.bin"
            train_buffer[:train_pos].tofile(str(shard_file))
            print(f"Wrote {shard_file} ({train_pos:,} tokens)", flush=True)
            total_train_tokens += train_pos
            train_shard_idx += 1
            train_pos = 0

    def flush_val():
        nonlocal val_shard_idx, val_pos, total_val_tokens
        if val_pos > 0 and val_path:
            shard_file = val_path / f"shard_{val_shard_idx:05d}.bin"
            val_buffer[:val_pos].tofile(str(shard_file))
            print(f"Wrote {shard_file} ({val_pos:,} tokens) [val]", flush=True)
            total_val_tokens += val_pos
            val_shard_idx += 1
            val_pos = 0

    def write_tokens(tokens: list[int], is_val: bool):
        nonlocal train_pos, val_pos
        if is_val:
            for token in tokens:
                val_buffer[val_pos] = token
                val_pos += 1
                if val_pos >= shard_size:
                    flush_val()
        else:
            for token in tokens:
                train_buffer[train_pos] = token
                train_pos += 1
                if train_pos >= shard_size:
                    flush_train()

    t0 = _time.perf_counter()

    for filepath in input_files:
        print(f"Processing {filepath}...", flush=True)
        line_batch = []

        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                line_batch.append(line)

                if len(line_batch) >= batch_size:
                    # Batch encode (parallel via Rust backend)
                    all_tokens = tokenizer.encode_batch(line_batch)
                    for text, tokens in zip(line_batch, all_tokens):
                        tokens.append(eos_id)
                        is_val = False
                        if val_path:
                            h = int.from_bytes(hashlib.md5(text.encode()).digest()[:4], "little")
                            is_val = h < val_threshold
                        write_tokens(tokens, is_val)

                    total_lines += len(line_batch)
                    if total_lines % 500_000 == 0:
                        elapsed = _time.perf_counter() - t0
                        rate = total_lines / elapsed
                        print(
                            f"  {total_lines:,} lines | "
                            f"train={total_train_tokens + train_pos:,} val={total_val_tokens + val_pos:,} tokens | "
                            f"{rate:.0f} lines/s",
                            flush=True,
                        )
                    line_batch = []

        # Process remaining lines in file
        if line_batch:
            all_tokens = tokenizer.encode_batch(line_batch)
            for text, tokens in zip(line_batch, all_tokens):
                tokens.append(eos_id)
                is_val = False
                if val_path:
                    h = int.from_bytes(hashlib.md5(text.encode()).digest()[:4], "little")
                    is_val = h < val_threshold
                write_tokens(tokens, is_val)
            total_lines += len(line_batch)
            line_batch = []

    # Flush remaining
    if train_pos > 0:
        shard_file = output_path / f"shard_{train_shard_idx:05d}.bin"
        train_buffer[:train_pos].tofile(str(shard_file))
        total_train_tokens += train_pos
        print(f"Wrote {shard_file} ({train_pos:,} tokens)", flush=True)

    if val_path and val_pos > 0:
        shard_file = val_path / f"shard_{val_shard_idx:05d}.bin"
        val_buffer[:val_pos].tofile(str(shard_file))
        total_val_tokens += val_pos
        print(f"Wrote {shard_file} ({val_pos:,} tokens) [val]")

    print(f"\nTotal: train={total_train_tokens:,} tokens, val={total_val_tokens:,} tokens")
