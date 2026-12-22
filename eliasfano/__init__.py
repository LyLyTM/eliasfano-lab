"""Elias-Fano monotone sequence encoding with rank/select bitvector."""

from .core import (
    BitVector,
    EliasFano,
    decode_nondecreasing,
    encode_nondecreasing,
    intersect_galloping,
    intersect_two_pointer,
    naive_bits,
    optimal_l,
    textbook_l,
    varint_delta_bytes,
)

__all__ = [
    "BitVector",
    "EliasFano",
    "decode_nondecreasing",
    "encode_nondecreasing",
    "intersect_galloping",
    "intersect_two_pointer",
    "naive_bits",
    "optimal_l",
    "textbook_l",
    "varint_delta_bytes",
]

__version__ = "0.1.0"
