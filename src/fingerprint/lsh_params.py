"""Optimal LSH parameter computation.

Computes the number of bands and rows that minimize the weighted sum of
false positive and false negative probabilities for a given similarity
threshold and number of permutations.

Based on the ``datasketch`` library's optimization approach.
"""

from scipy.integrate import quad as integrate


def optimal_param(
    threshold: float,
    num_perm: int,
    false_positive_weight: float = 0.5,
    false_negative_weight: float = 0.5,
) -> tuple[int, int]:
    """Compute optimal LSH bands and rows.

    Minimizes the weighted sum of false positive and false negative
    area under the S-curve for the given threshold and permutation count.

    Parameters
    ----------
    threshold : float
        Jaccard similarity threshold.
    num_perm : int
        Number of MinHash permutations.
    false_positive_weight : float
        Weight for false positive error (0 to 1).
    false_negative_weight : float
        Weight for false negative error (0 to 1).

    Returns
    -------
    tuple[int, int]
        Optimal (bands, rows) parameters.

    References
    ----------
    - https://huggingface.co/spaces/bigcode/near-deduplication
    - ``datasketch.lsh`` module
    """

    def _false_positive_area(threshold: float, b: int, r: int) -> float:
        def proba(s: float) -> float:
            return float(1 - (1 - s ** float(r)) ** float(b))
        a, _ = integrate(proba, 0.0, threshold)
        return float(a)

    def _false_negative_area(threshold: float, b: int, r: int) -> float:
        def proba(s: float) -> float:
            return float(1 - (1 - (1 - s ** float(r)) ** float(b)))
        a, _ = integrate(proba, threshold, 1.0)
        return float(a)

    min_error = float("inf")
    opt = (0, 0)
    for b in range(1, num_perm + 1):
        max_r = int(num_perm / b)
        for r in range(1, max_r + 1):
            fp = _false_positive_area(threshold, b, r)
            fn = _false_negative_area(threshold, b, r)
            error = fp * false_positive_weight + fn * false_negative_weight
            if error < min_error:
                min_error = error
                opt = (b, r)
    return opt
