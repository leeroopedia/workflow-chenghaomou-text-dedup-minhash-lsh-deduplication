#!/usr/bin/env python3
"""
MinHash LSH Deduplication Pipeline - Main Entry Point

Runs the full near-duplicate text detection pipeline using MinHash
fingerprinting with LSH banding and Polars-based clustering.

Usage:
    python scripts/run_dedup.py --config config/default.yaml
    python scripts/run_dedup.py --config config/default.yaml --num-perm 256 --threshold 0.8
    python scripts/run_dedup.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path so we can import src modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("minhash_dedup")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    # Override individual parameters
    parser.add_argument("--input-path", type=str, help="Override input data path")
    parser.add_argument("--output-dir", type=str, help="Override output directory")
    parser.add_argument("--text-column", type=str, help="Override text column name")
    parser.add_argument("--num-perm", type=int, help="Override number of permutations")
    parser.add_argument("--threshold", type=float, help="Override similarity threshold")
    parser.add_argument("--ngram-size", type=int, help="Override n-gram size")
    parser.add_argument("--min-length", type=int, help="Override minimum document length")
    parser.add_argument("--hash-func", choices=["xxh3", "sha1"], help="Override hash function")
    parser.add_argument("--hash-bits", type=int, choices=[16, 32, 64], help="Override hash bit width")
    parser.add_argument("--num-proc", type=int, help="Override number of parallel processes")
    parser.add_argument("--seed", type=int, help="Override random seed")
    parser.add_argument("--check-false-positive", action="store_true", help="Enable false positive verification")
    parser.add_argument("--save-clusters", action="store_true", help="Save cluster assignments")
    parser.add_argument("--skip-filtering", action="store_true", help="Skip duplicate removal (keep cluster labels only)")
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> dict:
    """Load config from YAML and apply CLI overrides."""
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error("Config file not found: %s", config_path)
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Apply CLI overrides
    if args.input_path:
        config["input"]["path"] = args.input_path
    if args.output_dir:
        config["output"]["output_dir"] = args.output_dir
    if args.text_column:
        config["input"]["text_column"] = args.text_column
    if args.num_perm is not None:
        config["algorithm"]["num_perm"] = args.num_perm
    if args.threshold is not None:
        config["algorithm"]["threshold"] = args.threshold
    if args.ngram_size is not None:
        config["algorithm"]["ngram_size"] = args.ngram_size
    if args.min_length is not None:
        config["algorithm"]["min_length"] = args.min_length
    if args.hash_func:
        config["algorithm"]["hash_func"] = args.hash_func
    if args.hash_bits is not None:
        config["algorithm"]["hash_bits"] = args.hash_bits
    if args.num_proc is not None:
        config["algorithm"]["num_proc"] = args.num_proc
    if args.seed is not None:
        config["algorithm"]["seed"] = args.seed
    if args.check_false_positive:
        config["algorithm"]["check_false_positive"] = True
    if args.save_clusters:
        config["output"]["save_clusters"] = True
    if args.skip_filtering:
        config["output"]["skip_filtering"] = True

    return config


def main() -> None:
    args = parse_args()
    config = load_config(args)

    logger.info("MinHash LSH Deduplication Pipeline")
    logger.info("Config: %s", args.config)
    logger.info("Input: %s (%s)", config["input"]["path"], config["input"]["type"])
    logger.info("Output: %s", config["output"]["output_dir"])
    logger.info(
        "Algorithm: num_perm=%d, threshold=%.2f, ngram_size=%d, hash=%s/%d-bit",
        config["algorithm"]["num_perm"],
        config["algorithm"]["threshold"],
        config["algorithm"].get("ngram_size", 5),
        config["algorithm"].get("hash_func", "xxh3"),
        config["algorithm"].get("hash_bits", 64),
    )

    from src.pipeline import run_pipeline

    summary = run_pipeline(config)

    logger.info("Pipeline complete!")
    logger.info("  Original records:  %d", summary["original_count"])
    logger.info("  After filtering:   %d", summary["filtered_count"])
    logger.info("  Final records:     %d", summary["final_count"])
    logger.info("  Duplicates removed: %d", summary["duplicates_removed"])


if __name__ == "__main__":
    main()
