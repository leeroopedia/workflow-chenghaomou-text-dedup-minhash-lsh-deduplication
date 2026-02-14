# MinHash LSH Text Deduplication

> Near-duplicate text detection using MinHash fingerprinting with Locality-Sensitive Hashing (LSH) banding and Polars-based clustering.

## Overview

### What is this?

A data processing pipeline that finds and removes near-duplicate documents from large text datasets. It uses MinHash signatures to create compact document fingerprints, then groups similar documents together using LSH banding -- a technique that avoids expensive pairwise comparisons by hashing signatures into buckets where only likely duplicates share the same bucket.

### Why use this?

Training machine learning models on duplicated data leads to memorization, biased evaluation, and wasted compute. Manually identifying near-duplicates in datasets with millions of documents is infeasible. This pipeline automates the process, scaling to large corpora through sub-quadratic candidate pair generation (LSH) and efficient connected-component clustering (Polars + polars-grouper).

### When to use this?

Use this pipeline when you have a text corpus and need to:
- Clean training data for language models by removing near-duplicate documents
- Reduce redundancy in web crawl data, academic paper collections, or news archives
- Identify clusters of similar content for analysis or deduplication audits

**Example use cases:**
- Deduplicating a Common Crawl subset before pretraining a language model
- Cleaning a HuggingFace dataset of near-duplicate entries
- Identifying plagiarism or content reuse across a document collection

---

## Quick Start

### Prerequisites

- Python 3.10+
- No GPU required (CPU-only pipeline)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-chenghaomou-text-dedup-minhash-lsh-deduplication.git
cd workflow-chenghaomou-text-dedup-minhash-lsh-deduplication
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with default configuration
python scripts/run_dedup.py --config config/default.yaml

# Override key parameters via CLI
python scripts/run_dedup.py \
    --config config/default.yaml \
    --input-path data/my_dataset \
    --output-dir output/deduped \
    --num-perm 256 \
    --threshold 0.8

# Enable false positive verification for higher precision
python scripts/run_dedup.py \
    --config config/default.yaml \
    --check-false-positive \
    --save-clusters

# See all options
python scripts/run_dedup.py --help
```

---

## Project Structure

```
workflow-chenghaomou-text-dedup-minhash-lsh-deduplication/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── pipeline.py               # Pipeline orchestration (Step 1-6)
│   ├── data_io/                  # Data loading and saving
│   │   ├── loader.py             # Dataset loading and preprocessing
│   │   └── saver.py              # Output saving with cluster export
│   ├── fingerprint/              # MinHash signature generation
│   │   ├── lsh_params.py         # Optimal LSH band/row computation
│   │   └── minhash.py            # MinHash embedding and hashing
│   ├── clustering/               # LSH-based duplicate clustering
│   │   └── lsh_cluster.py        # Band grouping and connected components
│   ├── verification/             # Optional false positive checking
│   │   └── false_positive.py     # Jaccard-based pair verification
│   └── utils/                    # Shared utilities
│       ├── hashfunc.py           # SHA-1 and xxHash3 wrappers
│       ├── tokenization.py       # N-gram tokenization
│       └── jaccard.py            # Jaccard similarity computation
├── scripts/
│   └── run_dedup.py              # CLI entry point
└── .gitignore
```

**Why this structure?** The pipeline has distinct stages (load, fingerprint, cluster, verify, save) that map cleanly to separate modules. Grouping by responsibility makes it easy to understand, test, and extend individual stages without touching the rest. The `src/pipeline.py` module orchestrates the stages in sequence, while `scripts/run_dedup.py` handles CLI argument parsing and configuration loading.

---

## Configuration

All settings are controlled via a YAML configuration file. CLI arguments override YAML values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `algorithm.num_perm` | Number of MinHash permutations. Higher = more accurate but slower. | `128` |
| `algorithm.threshold` | Jaccard similarity threshold for duplicate detection (0.0-1.0). | `0.7` |
| `algorithm.ngram_size` | N-gram size for tokenization. Larger = more specific matching. | `5` |
| `algorithm.min_length` | Minimum word tokens per document. Shorter documents are filtered. | `5` |
| `algorithm.hash_func` | Hash function: `"xxh3"` (fast) or `"sha1"` (cryptographic). | `"xxh3"` |
| `algorithm.hash_bits` | Hash bit width: `64` (default) or `32` (lower memory). | `64` |
| `algorithm.check_false_positive` | Enable Jaccard verification of LSH candidates. | `false` |
| `algorithm.seed` | Random seed for reproducibility. | `42` |
| `algorithm.num_proc` | Parallel workers (`-1` = all CPUs). | `-1` |
| `output.save_clusters` | Save cluster assignments as `clusters.pickle`. | `false` |
| `output.skip_filtering` | Keep all records with cluster labels (don't remove duplicates). | `false` |

### Input Formats

The pipeline supports two input modes:

1. **Local files** (`type: "local_files"`): Reads parquet, CSV, or JSON files from a directory.
2. **HuggingFace dataset** (`type: "huggingface"`): Loads a dataset saved with `Dataset.save_to_disk()`.

---

## Detailed Usage

### Step-by-Step Pipeline

The pipeline executes six stages:

1. **Configuration Loading** -- Parse YAML config and compute optimal LSH parameters (bands and rows) from the similarity threshold and permutation count.

2. **Data Loading & Preprocessing** -- Load the dataset, add internal index columns, and filter out documents shorter than `min_length` tokens.

3. **MinHash Fingerprinting** -- For each document: tokenize into n-grams, hash each n-gram, apply universal hashing permutations, take the minimum hash per permutation (the "min" in MinHash), then split the signature into LSH bands.

4. **LSH Clustering** -- Group documents sharing any LSH band bucket. Form candidate pairs within each bucket, then find connected components using `polars_grouper.super_merger` to assign cluster IDs.

5. **False Positive Verification** (optional) -- For each candidate cluster, compute actual Jaccard similarity between all document pairs. Only pairs meeting the threshold are kept as true duplicates.

6. **Duplicate Removal & Output** -- Keep one representative per cluster (the document with the smallest index). Save the deduplicated dataset to disk in HuggingFace Dataset format.

### Tuning Guide

- **Higher `num_perm`** (e.g., 256): More accurate similarity estimates, at the cost of more memory and compute during fingerprinting.
- **Lower `threshold`** (e.g., 0.5): Catches more duplicates but increases false positives. Consider enabling `check_false_positive` for precision.
- **Larger `ngram_size`** (e.g., 5-10): More specific matching. Size 1 treats individual words as features; size 5 requires 5-word sequences to match.
- **`check_false_positive: true`**: Recommended for high-precision applications. Adds a verification pass that computes exact Jaccard similarity.

### Output Format

The output directory contains:
- A HuggingFace Dataset (loadable with `datasets.load_from_disk()`)
- Optional `clusters.pickle` file mapping document indices to cluster representatives

```python
from datasets import load_from_disk

ds = load_from_disk("output/")
print(f"Deduplicated dataset: {len(ds)} records")
```

---

## How It Works

### MinHash + LSH in Brief

1. **MinHash** approximates Jaccard similarity between document token sets using compact fixed-size signatures. The probability that two documents' MinHash values agree equals their Jaccard similarity.

2. **LSH Banding** splits each signature into `b` bands of `r` rows. Two documents are candidates if they match in at least one complete band. The parameters `b` and `r` control the S-curve tradeoff between false positives and false negatives.

3. **Connected Components** merge all candidate pairs into clusters using a union-find approach (via Polars grouping and `polars_grouper`).

For more details, see:
- [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)
- [Mining of Massive Datasets, Ch. 3](http://www.mmds.org/)

---

## References

- [text-dedup](https://github.com/ChenghaoMou/text-dedup) -- Original implementation by Chenghao Mou
- [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) -- Lee et al., 2021
- [datasketch](https://github.com/ekzhu/datasketch) -- MinHash and LSH library (parameter optimization)
- [polars-grouper](https://github.com/abstractqqq/polars_grouper) -- Connected component finding for Polars DataFrames

---

## License

This project is based on [text-dedup](https://github.com/ChenghaoMou/text-dedup) which is licensed under the Apache License 2.0.
