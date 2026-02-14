"""Hash function wrappers for MinHash signature generation.

Provides SHA-1 and xxHash-based hash functions that produce integer
digests suitable for MinHash permutation hashing.
"""

import hashlib
import struct
from typing import Literal

import xxhash


def sha1_hash(data: bytes, d: int = 32) -> int:
    """Generate a d-bit hash value from the given data using SHA-1.

    Parameters
    ----------
    data : bytes
        The data to be hashed.
    d : int
        The number of bits of the hash value (32 or 64).

    Returns
    -------
    int
        The hash value.
    """
    digest = hashlib.sha1(data, usedforsecurity=False).digest()
    if d == 32:
        return int(struct.unpack("<I", digest[:4])[0])
    if d == 64:
        return int(struct.unpack("<Q", digest[:8])[0])
    return int.from_bytes(digest[: d // 8], byteorder="little")


def xxh3_hash(data: bytes, seed: int = 0, bits: int | Literal[32, 64, 128] = 32) -> int:
    """Generate a hash value using xxHash3.

    Parameters
    ----------
    data : bytes
        The data to be hashed.
    seed : int
        The seed for the hash function.
    bits : int
        The number of bits of the hash value (32, 64, or 128).

    Returns
    -------
    int
        The hash value.
    """
    match bits:
        case 32:
            return xxhash.xxh3_64_intdigest(data, seed) & 0xFFFFFFFF
        case 64:
            return xxhash.xxh3_64_intdigest(data, seed)
        case 128:
            return xxhash.xxh3_128_intdigest(data, seed)
        case _:
            return int.from_bytes(xxhash.xxh3_128_digest(data)[: bits // 8], byteorder="big")
