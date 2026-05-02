# Dataset Specification — Modèle La Fontaine

## Overview

This document describes the dataset mix used for training the La Fontaine fables generator.
Training is divided into three stages, each with a specific dataset mix tailored to progressively
specialize the model from general French language understanding to classical fable generation.

---

## Training Stages Summary

| Stage | Goal | Total Tokens | Duration (est.) |
|-------|------|-------------|-----------------|
| **Stage 1** — Pre-training | General French language | ~4.5B | ~33h |
| **Stage 2** — Continued Pre-training | Classical literary French | ~1B | ~10h |
| **Stage 3** — Fine-tuning | La Fontaine fable style | ~200M | ~5h |

---

## Stage 1 — Pre-training

### Goal
Teach the model general French language: grammar, vocabulary, syntax, common knowledge.
FineWeb2 is the primary source and should dominate this stage. Training is Chinchilla-optimal:
~1 epoch over the full dataset (no repetition).

### Dataset Mix (current implementation)

| # | Source | Documents | Tokens (est.) | License | HuggingFace ID / URL |
|---|--------|-----------|---------------|---------|----------------------|
| 1 | **FineWeb2 FR** | 20M | ~4B | ODC-BY | `HuggingFaceFW/fineweb-2` (name=`fra_Latn`) |
| 2 | **Gutenberg FR** | ~3K books | ~500M | Public Domain | `manu/project_gutenberg` (filter: `language=fr`) |
| **Total** | | | **~4.5B** | | |

### Data Preparation

The tokenization pipeline uses parallel batch encoding via the HuggingFace `tokenizers`
Rust backend (`encode_batch()` with batches of 10K lines, leveraging rayon for multi-core
parallelism).

Data is split deterministically into train/val using MD5 hashing of each line's content:
- **Train**: 98% of lines → `data/pretrain/train/shard_XXXXX.bin`
- **Val**: 2% of lines → `data/pretrain/val/shard_XXXXX.bin`

Each shard contains 100M tokens stored as `uint16` (sufficient for vocab_size=32768).

### Dataset Mix (aspirational, future scaling)

| # | Source | Tokens (effective) | Weight | License | HuggingFace ID / URL |
|---|--------|--------------------|--------|---------|----------------------|
| 1 | **FineWeb2 FR** | 35B | 88% | ODC-BY | `HuggingFaceFW/fineweb-2` (name=`fra_Latn`) |
| 2 | **Gutenberg FR** | 3B | 7% | Public Domain | `manu/project_gutenberg` (filter: `language=fr`) |
| 3 | **Gallica Plaintext FR** | 1.5B | 4% | Public Domain | See notes below |
| 4 | **Wikisource FR** | 500M | 1% | CC BY-SA | See notes below |
| **Total** | | **~40B** | **100%** | | |

> ⚠️ Gutenberg FR raw size is ~300-500M tokens. It must be **upsampled** (~6-8 passes)
> to reach the 3B effective token target. This is intentional given its high literary quality.

> ⚠️ Wikisource FR and Gallica do not have a clean ready-to-use HuggingFace dataset.
> See the **Download Notes** section below for instructions.

### Deduplication Requirements

Before mixing, all sources **except FineWeb2** must be deduplicated against FineWeb2:

- **Method**: MinHash LSH (128 permutations)
- **Similarity threshold**: 0.7 (remove candidate document if Jaccard similarity > 0.7 with any FineWeb2 document)
- **Scope**: Document-level deduplication
- **Priority**: FineWeb2 is the reference corpus. When a duplicate is found, keep the FineWeb2
  version and discard the candidate.

```python
# Deduplication config
MINHASH_NUM_PERM = 128
MINHASH_THRESHOLD = 0.7
TOKENIZATION = "word"  # Split on whitespace for hashing
