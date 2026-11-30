"""Reference data of the down-folding work (Stage 0 of ``docs/design/RPA_DOWNFOLDING_PLAN.md``).

These tests check that the frozen references are internally consistent; they compare nothing with jsiesta yet.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_FIXTURES = Path(__file__).parent / "fixtures"


def test_abinit_silicon_screening_reference_is_consistent() -> None:
    """Head of the inverse dielectric matrix against the printed dielectric constant; hermiticity; sizes."""
    ref = np.load(_FIXTURES / "abinit_rpa" / "si_rpa_reference.npz")
    for mesh, n_q in (("k4", 8), ("k6", 16)):
        epsm1 = ref[f"{mesh}_epsm1"]
        assert epsm1.shape == (n_q, 15, 15)
        assert ref[f"{mesh}_q"].shape == (n_q, 3)
        assert ref[f"{mesh}_g"].shape == (15, 3) and np.all(ref[f"{mesh}_g"][0] == 0)
        # Row 2 of the tables is the run the matrices come from (150 bands, 6 Ha).
        assert abs(1.0 / epsm1[0, 0, 0].real - ref[f"{mesh}_eps_macro"][2]) < 1e-3
        assert np.abs(epsm1 - epsm1.conj().transpose(0, 2, 1)).max() < 1e-6
        # Local fields reduce the screening; the head grows monotonically towards 1 away from q = 0.
        assert np.all(ref[f"{mesh}_eps_macro"] < ref[f"{mesh}_eps_macro_no_local_fields"])
        assert np.all(epsm1[1:, 0, 0].real > epsm1[0, 0, 0].real)
        assert np.all(epsm1[:, 0, 0].real < 1.0)
        gap = ref[f"{mesh}_eigenvalues_ha"][:, 4].min() - ref[f"{mesh}_eigenvalues_ha"][:, 3].max()
        assert 0.02 < gap < 0.03  # PBE indirect gap on these meshes, about 0.7 eV


def test_published_srvo3_interactions_are_ordered() -> None:
    """Every published set has U > U' > J > 0 and bare > cRPA > RPA where given."""
    data = json.loads((_FIXTURES / "crpa_published" / "srvo3_t2g.json").read_text())
    keys = {ref["key"] for ref in data["references"]}
    assert {"respack_oncv_qe", "respack_tm_xtapp", "vasp_wiki"} <= keys
    for ref in data["references"]:
        if ref["key"].startswith("respack") or ref["key"] == "vasp_wiki":
            for level in ("bare", "cRPA"):
                u, up, j = (ref[level][name] for name in ("U", "U_prime", "J"))
                assert u > up > j > 0
                # U' = U - 2J holds for a rotationally invariant interaction; for Wannier functions only roughly.
                assert abs(u - 2 * j - up) < 0.25
            assert ref["bare"]["U"] > ref["cRPA"]["U"]
            if "RPA" in ref:
                assert ref["cRPA"]["U"] > ref["RPA"]["U"]
