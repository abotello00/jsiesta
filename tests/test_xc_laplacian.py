"""Libxc functionals that need the Laplacian of the density are rejected when the functional is resolved."""

from __future__ import annotations

import pytest

import jax_siesta.xc.functional as xcf
from jax_siesta.core.ffi import ffi_backend_info, load_ffi_library
from jax_siesta.xc.functional import resolve_xc_spec

pytestmark = pytest.mark.skipif(not ffi_backend_info()["has_libxc"], reason="libjsiesta_ffi built without Libxc")


@pytest.mark.parametrize(
    "name",
    [
        "LIBXC-206",  # MGGA_X_BR89
        "LIBXC-208+231",  # MGGA_X_TB09 with TPSS correlation
        "LIBXC-700+702",  # SCAN-L, deorbitalised
        "LIBXC-263+702",  # SCAN exchange with SCAN-L correlation: the correlation id alone needs it
        "libxc-718+719",  # r2SCAN-L
    ],
)
def test_laplacian_functional_is_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="needs the Laplacian of the density, which jsiesta does not provide"):
        resolve_xc_spec(name)


@pytest.mark.parametrize("name", ["R2SCAN", "R2SCAN01", "SCAN", "TPSS", "LIBXC-263+267", "LIBXC-497+498", "PBE", "HSE06"])
def test_tau_only_and_semilocal_functionals_still_resolve(name: str) -> None:
    resolve_xc_spec(name)


def test_flag_from_the_library_agrees_with_the_id_list() -> None:
    """The Libxc flag read through the FFI handle and the fallback id list say the same for representative ids."""
    lib = load_ffi_library()
    for fid in (206, 208, 700, 702, 718, 719, 263, 267, 497, 498, 202, 231, 645, 642):
        flag = xcf._libxc_needs_laplacian(lib, fid)
        assert flag is not None, "Libxc's C interface is not reachable through libjsiesta_ffi"
        assert flag == (fid in xcf._LIBXC_LAPLACIAN_IDS), fid


def test_id_list_is_used_when_the_flag_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(xcf, "_libxc_needs_laplacian", lambda lib, fid: None)
    with pytest.raises(ValueError, match="Libxc id 206 needs the Laplacian"):
        resolve_xc_spec("LIBXC-206")
    resolve_xc_spec("LIBXC-497+498")
