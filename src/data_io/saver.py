"""Dataset saving utilities.

Handles writing the deduplicated dataset to disk in HuggingFace
Dataset format, with optional cluster assignment export.
"""

import logging
import pickle
from pathlib import Path
from typing import Any

from datasets import Dataset

logger = logging.getLogger(__name__)


def save_dataset(
    config: dict[str, Any],
    *,
    final_data: Dataset,
    clusters: dict[int, int],
    num_proc: int = 1,
) -> None:
    """Save the deduplicated dataset and optional cluster metadata.

    Parameters
    ----------
    config : dict
        Full pipeline configuration dictionary.
    final_data : Dataset
        The deduplicated dataset to save.
    clusters : dict[int, int]
        Mapping of document index to cluster representative index.
    num_proc : int
        Number of parallel processes for saving.
    """
    output_cfg = config["output"]
    output_dir = Path(output_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    save_clusters = output_cfg.get("save_clusters", False)
    keep_index = output_cfg.get("keep_index_column", False)
    keep_cluster = output_cfg.get("keep_cluster_column", False)

    if save_clusters:
        if not keep_index:
            logger.warning("Saving clusters requires keep_index_column=true; enabling it.")
            keep_index = True
        cluster_path = output_dir / "clusters.pickle"
        with open(cluster_path, "wb") as f:
            pickle.dump(clusters, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved cluster assignments to %s", cluster_path)

    columns_to_remove: set[str] = {"__INDEX__", "__CLUSTER__"}
    if keep_index:
        columns_to_remove.discard("__INDEX__")
    if keep_cluster or save_clusters:
        columns_to_remove.discard("__CLUSTER__")

    existing_cols = set(final_data.column_names)
    to_remove = [c for c in columns_to_remove if c in existing_cols]
    if to_remove:
        final_data = final_data.remove_columns(to_remove)

    final_data.save_to_disk(str(output_dir), num_proc=num_proc)
    logger.info("Saved %d records to %s", len(final_data), output_dir)
