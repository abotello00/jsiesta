"""Bitwise equality on the CPU, rounding-level agreement on the GPU, for tests that compare two runs of one computation.

The CPU mesh kernels (``rhoofd``, ``vmat``, ``dfscf``) sum in a fixed order (OpenMP owner-computes), so two runs of
the same computation are bitwise equal, and the tests assert exactly that. The CUDA kernels accumulate with
``atomicAdd``: the summation order, and with it the last bits, change from run to run, and such comparisons hold to
rounding only (A100 runs of reports/perf/job30625541). Every caller passes its own GPU tolerance, with the measured
difference it is based on next to it. Imported by the test modules (``tests`` is on ``sys.path`` under pytest).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import numpy as np


def on_gpu() -> bool:
    """True when JAX's default backend is a GPU, so the CUDA mesh kernels run (pattern of ``test_phase3_cuda``)."""
    return jax.default_backend() == "gpu"


def assert_bitwise_on_cpu(actual: Any, desired: Any, *, gpu_atol: float, err_msg: str = "") -> None:
    """Assert ``actual`` equals ``desired`` bit for bit on the CPU, and to ``gpu_atol`` (absolute) on the GPU.

    Arrays (and scalars) are compared with ``np.array_equal`` on the CPU: no tolerance, same shape, NaN unequal.
    A mapping (an energies dictionary) is compared with ``==`` on the CPU, and key by key on the GPU.
    """
    if isinstance(desired, Mapping):
        if not on_gpu():
            if actual != desired:
                keys = sorted({*actual, *desired})
                differing = {
                    k: (actual.get(k), desired.get(k)) for k in keys if actual.get(k) != desired.get(k)
                }
                raise AssertionError(f"{err_msg}: differing items (actual, desired) {differing}")
            return
        assert actual.keys() == desired.keys(), err_msg
        for key in desired:
            np.testing.assert_allclose(
                actual[key], desired[key], rtol=0.0, atol=gpu_atol, err_msg=f"{err_msg} {key}"
            )
        return
    a, d = np.asarray(actual), np.asarray(desired)
    if not on_gpu():
        if not np.array_equal(a, d):
            diff = float(np.max(np.abs(a - d))) if a.shape == d.shape else float("nan")
            raise AssertionError(
                f"{err_msg}: not bitwise equal (shapes {a.shape}, {d.shape}; max |diff| {diff})"
            )
        return
    np.testing.assert_allclose(a, d, rtol=0.0, atol=gpu_atol, err_msg=err_msg)
