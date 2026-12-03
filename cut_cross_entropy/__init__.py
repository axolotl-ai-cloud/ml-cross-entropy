# Copyright (C) 2024 Apple Inc. All Rights Reserved.
from cut_cross_entropy.cce_utils import LinearCrossEntropyImpl
from cut_cross_entropy.linear_cross_entropy import (
    LinearCrossEntropy,
    linear_cross_entropy,
)
from cut_cross_entropy.utils import recommend_c_grad_chunk_size
from cut_cross_entropy.vocab_parallel import VocabParallelOptions

__all__ = [
    "LinearCrossEntropy",
    "LinearCrossEntropyImpl",
    "linear_cross_entropy",
    "recommend_c_grad_chunk_size",
    "VocabParallelOptions",
]


try:
    from cut_cross_entropy._version import __version__
except ImportError:  # running from a source tree that was never built or installed
    __version__ = "0.0.0+unknown"
