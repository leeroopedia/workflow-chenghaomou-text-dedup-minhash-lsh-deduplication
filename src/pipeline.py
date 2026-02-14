"""MinHash LSH Deduplication Pipeline orchestration.

Coordinates the full deduplication workflow: loading data, filtering,
fingerprinting, clustering, optional verification, and saving results.
"""

import logging
import time
from typing import Any

from datasets import Dataset

from src.clustering.lsh_cluster import assign_clusters, cluster_signatures
from src.data_io.loader import filter_short_documents, load_dataset
from src.data_io.saver import save_dataset
from src.fingerprint.minhash import fingerprint_dataset
from src.verification.false_positive import check_false_positives

logger = logging.getLogger(__name__)


def run_pipeline(config: dict[str, Any]) -> dict[str, Any]:
    """Execute the full MinHash LSH deduplication pipeline.

    Steps:
    1. Load and preprocess data
    2. Filter short documents
    3. Compute MinHash fingerprints
    4. Cluster via LSH banding
    5. (Optional) Verify false positives
    6. Remove duplicates and save

    Parameters
    ----------
    config : dict
        Full pipeline configuration dictionary.

    Returns
    -------
    dict[str, Any]
        Summary statistics including record counts and timing.
    """
    algo = config["algorithm"]
    text_column = config["input"]["text_column"]
    num_proc = _resolve_num_proc(config)
    timings: dict[str, float] = {}

    logger.info("Starting MinHash LSH Deduplication Pipeline")

    # Step 1-2: Load and preprocess
    t0 = time.perf_counter()
    ds = load_dataset(config)
    ds, original_len, filtered_len = filter_short_documents(
        ds,
        text_column=text_column,
        min_length=algo.get("min_length", 5),
        ngram_size=algo.get("ngram_size", 5),
        num_proc=num_proc,
    )
    timings["preprocessing"] = time.perf_counter() - t0
    logger.info("Loaded %d records, %d after filtering", original_len, filtered_len)

    # Step 3: MinHash fingerprinting
    t0 = time.perf_counter()
    embedded = fingerprint_dataset(ds, config)
    timings["fingerprinting"] = time.perf_counter() - t0

    # Step 4: LSH clustering
    t0 = time.perf_counter()
    assignment = cluster_signatures(embedded)
    ds = assign_clusters(ds, assignment, config)
    timings["clustering"] = time.perf_counter() - t0

    # Step 5: False positive verification (optional)
    t0 = time.perf_counter()
    if algo.get("check_false_positive", False):
        ds, assignment = check_false_positives(ds, config)
    timings["verification"] = time.perf_counter() - t0

    # Step 6: Remove duplicates and save
    t0 = time.perf_counter()
    final_data = _remove_duplicates(ds, config)
    timings["filtering"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    save_dataset(config, final_data=final_data, clusters=assignment, num_proc=num_proc)
    timings["saving"] = time.perf_counter() - t0

    # Clean cache if requested
    if config["output"].get("clean_cache", False):
        ds.cleanup_cache_files()
        final_data.cleanup_cache_files()

    total_time = sum(timings.values())
    timings["total"] = total_time

    _report(timings, original_len, len(final_data))

    return {
        "original_count": original_len,
        "filtered_count": filtered_len,
        "final_count": len(final_data),
        "duplicates_removed": filtered_len - len(final_data),
        "timings": timings,
    }


def _remove_duplicates(ds: Dataset, config: dict[str, Any]) -> Dataset:
    """Remove duplicate records, keeping only cluster representatives."""
    index_column = "__INDEX__"
    cluster_column = "__CLUSTER__"
    num_proc = _resolve_num_proc(config)

    if not config["output"].get("skip_filtering", False):
        result: Dataset = ds.filter(
            function=lambda record: record[cluster_column] == record[index_column],
            with_indices=False,
            num_proc=num_proc,
            desc="Removing duplicates...",
        )
        return result
    return ds


def _report(timings: dict[str, float], before: int, after: int) -> None:
    """Log pipeline timing and record counts."""
    total = timings.get("total", 0)
    for name, elapsed in timings.items():
        if name == "total":
            logger.info("  %-20s %8.2f s", name, elapsed)
        else:
            pct = (elapsed / total * 100) if total > 0 else 0
            logger.info("  %-20s %8.2f s (%5.1f%%)", name, elapsed, pct)
    logger.info("Records: %d -> %d (removed %d)", before, after, before - after)


def _resolve_num_proc(config: dict[str, Any]) -> int:
    """Resolve number of processes from config."""
    import os
    num_proc = config["algorithm"].get("num_proc", -1)
    if num_proc <= 0:
        return max(1, os.cpu_count() or 1)
    return num_proc
