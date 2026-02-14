"""LSH-based clustering using Polars and connected component merging.

Groups documents by their LSH band signatures, forms candidate pairs,
and finds connected components using the polars-grouper library to
produce final cluster assignments.
"""

import logging
from typing import Any

import polars as pl
from datasets import Dataset
from polars.dataframe import DataFrame
from polars_grouper import super_merger

logger = logging.getLogger(__name__)


def cluster_signatures(ds: Dataset, index_column: str = "__INDEX__") -> dict[int, int]:
    """Find duplicate clusters from MinHash band signatures.

    Documents sharing at least one LSH bucket are candidate duplicates.
    Connected components are computed via ``polars_grouper.super_merger``
    to produce the final cluster mapping.

    Parameters
    ----------
    ds : Dataset
        The fingerprinted dataset with columns ``__band_idx__``,
        ``__band_val__``, and the index column.
    index_column : str
        Name of the document index column.

    Returns
    -------
    dict[int, int]
        Mapping of document index to cluster representative (minimum
        index in the connected component).
    """
    signatures: DataFrame = ds.select_columns(
        ["__band_idx__", "__band_val__", index_column]
    ).to_polars()

    # Group by band index + band value to find candidate buckets
    clusters = (
        signatures.group_by(["__band_idx__", "__band_val__"])
        .agg(pl.col(index_column))
        .filter(pl.col(index_column).list.len() > 1)
        .select(pl.col(index_column).alias("values"))
        .with_row_index(name="index")
    )

    # Generate candidate pairs within each bucket
    exploded_df = clusters.explode("values")
    combinations = (
        exploded_df.join(exploded_df, on="index")
        .filter(pl.col("values") < pl.col("values_right"))
        .rename({"values": "src", "values_right": "dst"})
        .drop("index")
    )

    # Find connected components
    grouped = super_merger(combinations, from_col_name="src", to_col_name="dst")
    mapping = pl.concat([
        grouped.select(pl.col("src").alias("id"), pl.col("group").alias("cluster")).unique(),
        grouped.select(pl.col("dst").alias("id"), pl.col("group").alias("cluster")).unique(),
    ]).unique()

    result = dict(mapping.iter_rows(named=False))
    logger.info("Found %d documents in %d clusters", len(result), len(set(result.values())))
    return result


def assign_clusters(
    ds: Dataset,
    parents: dict[int, int],
    config: dict[str, Any],
) -> Dataset:
    """Add cluster assignment and duplicate flag columns to the dataset.

    Parameters
    ----------
    ds : Dataset
        The original dataset with text and index columns.
    parents : dict[int, int]
        Mapping of document index to cluster representative.
    config : dict
        Full pipeline configuration.

    Returns
    -------
    Dataset
        Dataset with added ``__CLUSTER__`` and ``__duplicate__`` columns.
    """
    index_column = "__INDEX__"
    cluster_column = "__CLUSTER__"
    num_proc = _resolve_num_proc(config)

    ds = ds.map(
        function=lambda record: {
            cluster_column: parents.get(record[index_column], record[index_column]),
            "__duplicate__": record[index_column] in parents,
        },
        with_indices=False,
        num_proc=num_proc,
        desc="Assigning clusters...",
    )
    return ds


def _resolve_num_proc(config: dict[str, Any]) -> int:
    """Resolve number of processes from config."""
    import os
    num_proc = config["algorithm"].get("num_proc", -1)
    if num_proc <= 0:
        return max(1, os.cpu_count() or 1)
    return num_proc
