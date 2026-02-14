"""Dataset loading and preprocessing.

Handles loading text data from local files (parquet, csv, json) or
HuggingFace datasets, adding internal index columns, and filtering
short documents before the fingerprinting stage.
"""

import logging
from typing import Any

from datasets import Dataset
from datasets import disable_progress_bars
from datasets import enable_progress_bars
from datasets import load_dataset as hf_load_dataset
from datasets import load_from_disk as hf_load_from_disk

logger = logging.getLogger(__name__)


class InvalidDatasetTypeError(Exception):
    """Raised when a loaded dataset is not a flat Dataset object."""

    def __init__(self, data_type: type) -> None:
        super().__init__(f"Expected Dataset object, got {data_type}")


def load_dataset(config: dict[str, Any]) -> Dataset:
    """Load a dataset according to the input configuration.

    Supports two input types:
    - ``local_files``: Load from local parquet/csv/json files via
      ``datasets.load_dataset``.
    - ``huggingface``: Load a saved HuggingFace Dataset from disk via
      ``datasets.load_from_disk``.

    An internal index column (``__INDEX__``) is added to every record
    for tracking documents through the pipeline.

    Parameters
    ----------
    config : dict
        Full pipeline configuration dictionary.

    Returns
    -------
    Dataset
        The loaded dataset with an ``__INDEX__`` column.

    Raises
    ------
    InvalidDatasetTypeError
        If the loaded object is not a flat ``Dataset``.
    ValueError
        If the input type is not recognized.
    """
    input_cfg = config["input"]
    input_type = input_cfg["type"]
    index_column = "__INDEX__"
    num_proc = _resolve_num_proc(config)

    if input_type == "huggingface":
        disable_progress_bars()
        ds = hf_load_from_disk(input_cfg["path"])
        enable_progress_bars()
    elif input_type == "local_files":
        read_args: dict[str, Any] = {
            "data_dir": input_cfg["path"],
            "split": input_cfg.get("split", "train"),
        }
        file_type = input_cfg.get("file_type", "parquet")
        disable_progress_bars()
        ds = hf_load_dataset(file_type, **read_args)
        enable_progress_bars()
    else:
        raise ValueError(f"Unknown input type: {input_type}")

    if not isinstance(ds, Dataset):
        raise InvalidDatasetTypeError(type(ds))

    ds = ds.map(
        lambda _, i: {index_column: i},
        with_indices=True,
        num_proc=num_proc,
        desc="Indexing",
    )
    return ds


def filter_short_documents(
    ds: Dataset,
    text_column: str,
    min_length: int,
    ngram_size: int,
    num_proc: int,
) -> tuple[Dataset, int, int]:
    """Filter out documents that are too short for meaningful fingerprinting.

    Parameters
    ----------
    ds : Dataset
        The input dataset.
    text_column : str
        Name of the column containing text.
    min_length : int
        Minimum number of word tokens required.
    ngram_size : int
        N-gram size (unused directly, but included for consistency).
    num_proc : int
        Number of parallel workers.

    Returns
    -------
    tuple[Dataset, int, int]
        (filtered_dataset, original_length, filtered_length)
    """
    from src.utils.tokenization import tokenize

    original_len = len(ds)

    def keep(text: str) -> bool:
        return len(tokenize(text)) >= min_length

    result: Dataset = ds.filter(
        keep,
        input_columns=[text_column],
        num_proc=num_proc,
        desc="Filtering short documents...",
    )
    filtered_len = len(result)
    logger.info("Filtered %d -> %d records (removed %d)", original_len, filtered_len, original_len - filtered_len)
    return result, original_len, filtered_len


def _resolve_num_proc(config: dict[str, Any]) -> int:
    """Resolve the number of processes from config."""
    import os

    num_proc = config["algorithm"].get("num_proc", -1)
    if num_proc <= 0:
        return max(1, os.cpu_count() or 1)
    return num_proc
