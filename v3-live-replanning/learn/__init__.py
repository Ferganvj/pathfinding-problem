"""Learned perception (M7) and the loop that improves it (M8).

Everything runs on numpy: the camera and grid are fixed, so a small model that
looks at one 10 mm tile at a time is enough to start with, trains in under a
minute on a laptop CPU and answers in about 2 ms per frame.

One thread per matrix product: these matrices are small, and numpy's maths library
otherwise uses every core, which makes training about 8 times slower. It reads the
setting when numpy is first imported, so programs call `one_thread()` before that;
processes they start inherit it.
"""
import os


def one_thread() -> None:
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
