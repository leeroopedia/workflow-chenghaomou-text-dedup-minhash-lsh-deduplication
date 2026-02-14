"""False positive verification for LSH candidate pairs.

Optionally verifies that candidate duplicate pairs identified by LSH
are genuine near-duplicates by computing exact Jaccard similarity on
their n-gram token sets. This improves precision at the cost of
additional computation.
"""

import logging
from typing import Any

import polars as pl
from datasets import Dataset

from src.fingerprint.minhash import build_ngrams_func
from src.utils.jaccard import jaccard_similarity

logger = logging.getLogger(__name__)


def check_false_positives(
    ds: Dataset,
    config: dict[str, Any],
) -> tuple[Dataset, dict[int, int]]:
    """Verify candidate duplicates using exact Jaccard similarity.

    For each cluster, all pairs of candidate documents are compared.
    Only pairs whose Jaccard similarity meets the threshold are kept
    as true duplicates. Cluster assignments are updated accordingly.

    Parameters
    ----------
    ds : Dataset
        The dataset with cluster assignments and ``__duplicate__`` flags.
    config : dict
        Full pipeline configuration.

    Returns
    -------
    tuple[Dataset, dict[int, int]]
        Updated dataset with refined clusters, and the new parent mapping.
    """
    algo = config["algorithm"]
    text_column = config["input"]["text_column"]
    index_column = "__INDEX__"
    cluster_column = "__CLUSTER__"
    threshold = algo["threshold"]
    num_proc = _resolve_num_proc(config)

    ngrams_func = build_ngrams_func(algo.get("ngram_size", 5), algo.get("min_length", 5))

    # Select only candidate duplicates
    ds_candidates = ds.filter(
        function=lambda x: x["__duplicate__"],
        num_proc=num_proc,
    )

    candidates = ds_candidates.select_columns(
        [index_column, text_column, cluster_column]
    ).to_polars()

    cluster_num = candidates.unique(cluster_column).shape[0]

    # Self-join within clusters to get all pairs
    candidates = candidates.join(candidates, on=cluster_column).filter(
        pl.col(index_column) < pl.col(f"{index_column}_right")
    )
    verified_pairs = len(candidates)

    # Compute Jaccard similarity for each pair
    results = (
        candidates.with_columns(
            jaccard_score=pl.struct(pl.all()).map_elements(
                lambda record: jaccard_similarity(
                    set(ngrams_func(record[text_column])),
                    set(ngrams_func(record[f"{text_column}_right"])),
                ),
                return_dtype=pl.Float64,
            )
        )
        .filter(pl.col("jaccard_score") >= threshold)
        .with_columns([
            pl.col(index_column).alias("idx1"),
            pl.col(f"{index_column}_right").alias("idx2"),
        ])
    )

    # Rebuild cluster assignments from verified pairs
    assignment = (
        results.select([pl.col("idx1").alias("idx"), pl.col(cluster_column)])
        .vstack(results.select([pl.col("idx2").alias("idx"), pl.col(cluster_column)]))
        .unique()
        .group_by(cluster_column)
        .agg(pl.col("idx"), pl.min("idx").alias("cluster_id"))
        .select([pl.col("idx"), pl.col("cluster_id")])
        .explode("idx")
    )

    new_parents = dict(assignment.iter_rows(named=False))
    total_true_positives = len(new_parents)
    total_false_positives = len(ds_candidates) - total_true_positives
    total_true_positive_clusters = len(set(new_parents.values()))

    logger.info("Verified %d clusters / %d pairs", cluster_num, verified_pairs)
    logger.info("False Positives: %d", total_false_positives)
    logger.info("True Positives: %d", total_true_positives)
    logger.info("True Clusters: %d", total_true_positive_clusters)

    # Update cluster assignments
    ds = ds.map(
        function=lambda record: {
            cluster_column: new_parents.get(
                record[index_column],
                record[index_column],
            )
        },
        with_indices=False,
        num_proc=num_proc,
        desc="Updating clusters...",
    )

    return ds, new_parents


def _resolve_num_proc(config: dict[str, Any]) -> int:
    """Resolve number of processes from config."""
    import os
    num_proc = config["algorithm"].get("num_proc", -1)
    if num_proc <= 0:
        return max(1, os.cpu_count() or 1)
    return num_proc
