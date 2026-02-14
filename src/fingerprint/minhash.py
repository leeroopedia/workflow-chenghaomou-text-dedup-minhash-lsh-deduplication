"""MinHash fingerprinting.

Generates MinHash signatures for documents using universal hashing.
Each document is tokenized into n-grams, hashed, and then permuted
to produce a compact signature. The signature is then split into bands
for LSH bucketing.
"""

import logging
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import numpy.typing as npt
from datasets import Dataset

from src.utils.hashfunc import sha1_hash, xxh3_hash
from src.utils.tokenization import ngrams, tokenize

logger = logging.getLogger(__name__)

# Hash configuration: (dtype, max_hash, modulo_prime)
HASH_CONFIG: dict[int, tuple[type, Any, Any]] = {
    64: (np.uint64, np.uint32((1 << 32) - 1), np.uint64((1 << 61) - 1)),
    32: (np.uint32, np.uint32((1 << 32) - 1), np.uint32((1 << 32) - 5)),
    16: (np.uint16, np.uint16((1 << 16) - 1), np.uint16((1 << 16) - 15)),
}


def build_hash_func(hash_func_name: str, hash_bits: int, seed: int) -> Callable[[bytes], int]:
    """Build a hash function from configuration.

    Parameters
    ----------
    hash_func_name : str
        Hash function name: "xxh3" or "sha1".
    hash_bits : int
        Hash bit width (16, 32, or 64).
    seed : int
        Random seed for xxh3.

    Returns
    -------
    Callable[[bytes], int]
        A function that hashes bytes to an integer.
    """
    if hash_func_name == "sha1":
        return partial(sha1_hash, d=min(hash_bits, 32))
    return partial(xxh3_hash, seed=seed, bits=min(hash_bits, 32))


def build_ngrams_func(ngram_size: int, min_length: int) -> Callable[[str], set[bytes]]:
    """Build a function that extracts byte n-gram sets from text.

    Parameters
    ----------
    ngram_size : int
        The n-gram size.
    min_length : int
        Minimum token count for a document to produce n-grams.

    Returns
    -------
    Callable[[str], set[bytes]]
        A function mapping text to a set of byte n-grams.
    """
    def f(content: str) -> set[bytes]:
        tokens = tokenize(content)
        return {
            bytes(" ".join(t).lower(), "utf-8")
            for t in ngrams(tokens, ngram_size, min_length)
        }
    return f


def compute_permutations(
    num_perm: int,
    modulo_prime: Any,
    dtype: type,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate random permutation coefficients for universal hashing.

    For MinHash, we create many hash functions via the formula:
    ``new_hash = (a * base_hash + b) % prime & max_hash``

    Parameters
    ----------
    num_perm : int
        Number of permutations (hash functions).
    modulo_prime : Any
        The prime modulus for the hash family.
    dtype : type
        NumPy dtype for the coefficients.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Arrays (a, b) of shape (num_perm,) each.
    """
    rng = np.random.RandomState(seed)
    a = rng.randint(1, modulo_prime, size=(num_perm,), dtype=dtype)
    b = rng.randint(0, modulo_prime, size=(num_perm,), dtype=dtype)
    return a, b


def compute_hash_ranges(bands: int, rows: int) -> list[tuple[int, int]]:
    """Compute the index ranges for splitting signatures into bands.

    Parameters
    ----------
    bands : int
        Number of LSH bands.
    rows : int
        Number of rows per band.

    Returns
    -------
    list[tuple[int, int]]
        List of (start, end) index pairs for each band.
    """
    return [(i * rows, (i + 1) * rows) for i in range(bands)]


def build_embed_func(
    a: np.ndarray,
    b: np.ndarray,
    hash_func: Callable[[bytes], int],
    hash_ranges: list[tuple[int, int]],
    ngrams_func: Callable[[str], set[bytes]],
    num_perm: int,
    modulo_prime: Any,
    max_hash: Any,
    dtype: type,
    index_column: str = "__INDEX__",
) -> Callable[[list[str], list[int]], dict[str, list[int | bytes]]]:
    """Build the MinHash embedding function for Dataset.map().

    Each document is tokenized, hashed, permuted, and split into LSH
    bands, producing band index/value pairs.

    Parameters
    ----------
    a : np.ndarray
        Permutation multiplier coefficients.
    b : np.ndarray
        Permutation additive coefficients.
    hash_func : Callable
        Base hash function.
    hash_ranges : list[tuple[int, int]]
        Band index ranges.
    ngrams_func : Callable
        Function to extract byte n-gram sets.
    num_perm : int
        Number of permutations.
    modulo_prime : Any
        Prime modulus.
    max_hash : Any
        Maximum hash value mask.
    dtype : type
        NumPy dtype.
    index_column : str
        Name of the index column.

    Returns
    -------
    Callable
        An embedding function for ``Dataset.map(batched=True, batch_size=1)``.
    """
    def embed(text_col: list[str], idx_col: list[int]) -> dict[str, list[int | bytes]]:
        content: str = text_col[0]
        idx: int = idx_col[0]
        tokens: set[bytes] = ngrams_func(content)
        hashvalues: npt.NDArray[Any] = np.array(
            [hash_func(token) for token in tokens], dtype=dtype
        ).reshape(len(tokens), 1)
        # Universal hashing: (a * hash + b) mod prime & max_hash
        hashvalues = (hashvalues * a + b) % modulo_prime & max_hash
        # MinHash: take the minimum across all token hashes per permutation
        masks: npt.NDArray[Any] = np.full(shape=num_perm, dtype=dtype, fill_value=max_hash)
        hashvalues = np.vstack([hashvalues, masks]).min(axis=0)
        return {
            "__band_idx__": list(range(len(hash_ranges))),
            "__band_val__": [bytes(hashvalues[start:end].byteswap().data) for start, end in hash_ranges],
            index_column: [idx for _ in hash_ranges],
        }
    return embed


def fingerprint_dataset(
    ds: Dataset,
    config: dict[str, Any],
) -> Dataset:
    """Compute MinHash fingerprints for every document in the dataset.

    Parameters
    ----------
    ds : Dataset
        The preprocessed dataset with text and index columns.
    config : dict
        Full pipeline configuration.

    Returns
    -------
    Dataset
        A new dataset with columns ``__band_idx__``, ``__band_val__``,
        and ``__INDEX__`` (one row per band per document).
    """
    algo = config["algorithm"]
    text_column = config["input"]["text_column"]
    index_column = "__INDEX__"
    hash_bits = algo.get("hash_bits", 64)
    num_perm = algo["num_perm"]
    seed = algo.get("seed", 42)
    num_proc = _resolve_num_proc(config)

    dtype, max_hash, modulo_prime = HASH_CONFIG[hash_bits]
    hash_func = build_hash_func(algo.get("hash_func", "xxh3"), hash_bits, seed)
    ngrams_func = build_ngrams_func(algo.get("ngram_size", 5), algo.get("min_length", 5))
    a, b = compute_permutations(num_perm, modulo_prime, dtype, seed)

    from src.fingerprint.lsh_params import optimal_param
    bands, rows = optimal_param(
        algo["threshold"],
        num_perm,
        algo.get("false_positive_weight", 0.5),
        algo.get("false_negative_weight", 0.5),
    )
    logger.info("LSH parameters: bands=%d, rows=%d (num_perm=%d, threshold=%.2f)", bands, rows, num_perm, algo["threshold"])
    hash_ranges = compute_hash_ranges(bands, rows)

    embed_func = build_embed_func(
        a, b, hash_func, hash_ranges, ngrams_func,
        num_perm, modulo_prime, max_hash, dtype, index_column,
    )

    result: Dataset = ds.map(
        function=embed_func,
        input_columns=[text_column, index_column],
        remove_columns=[col for col in ds.column_names if col != index_column],
        num_proc=num_proc,
        batched=True,
        batch_size=1,
        desc="Fingerprinting...",
    )
    return result


def _resolve_num_proc(config: dict[str, Any]) -> int:
    """Resolve number of processes from config."""
    import os
    num_proc = config["algorithm"].get("num_proc", -1)
    if num_proc <= 0:
        return max(1, os.cpu_count() or 1)
    return num_proc
