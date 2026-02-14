"""Jaccard similarity computation.

Used during the optional false positive verification step to compute
exact set-based similarity between candidate duplicate documents.
"""


def jaccard_similarity(
    doc1: set[str] | set[bytes],
    doc2: set[str] | set[bytes],
) -> float:
    """Compute the Jaccard similarity between two sets of tokens.

    Parameters
    ----------
    doc1 : set[str] | set[bytes]
        The first set of tokens.
    doc2 : set[str] | set[bytes]
        The second set of tokens.

    Returns
    -------
    float
        The Jaccard similarity, ranging from 0.0 (no overlap) to 1.0 (identical).
        Returns 1.0 if both sets are empty.
    """
    if (union_size := len(doc1 | doc2)) == 0:
        return 1.0
    return len(doc1 & doc2) / union_size
