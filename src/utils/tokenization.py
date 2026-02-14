"""N-gram tokenization utilities.

Provides functions for splitting text into word tokens and generating
n-gram sequences used by the MinHash fingerprinting step.
"""

from collections.abc import Iterator
from itertools import tee

import regex as re

# Compiled regex for splitting on non-word characters
NON_ALPHA = re.compile(r"\W", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenize text by splitting on non-word characters and lowercasing.

    Parameters
    ----------
    text : str
        The input text to tokenize.

    Returns
    -------
    list[str]
        List of non-empty lowercase tokens.
    """
    return [t for t in NON_ALPHA.split(text.lower()) if t]


def ngrams(sequence: list[str], n: int, min_length: int = 5) -> Iterator[tuple[str, ...]]:
    """Generate n-grams from a sequence of tokens.

    Parameters
    ----------
    sequence : list[str]
        The sequence of tokens.
    n : int
        The n-gram size.
    min_length : int
        Minimum sequence length to produce n-grams. Sequences shorter
        than this return an empty iterator.

    Returns
    -------
    Iterator[tuple[str, ...]]
        An iterator of n-gram tuples.
    """
    if len(sequence) < min_length:
        return iter([])
    if len(sequence) < n:
        return iter([tuple(sequence)])
    iterables = tee(iter(sequence), n)
    for i, sub_iterable in enumerate(iterables):
        for _ in range(i):
            next(sub_iterable, None)
    return zip(*iterables, strict=False)
