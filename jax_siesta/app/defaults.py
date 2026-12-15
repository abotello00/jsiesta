r"""The defaults of the user-facing interfaces, in one table shared by the input-file reader and the Python API.

Theory:
    A calculation set up from an ``.fdf`` file and the same calculation set up with
    ``Calculation.from_structure`` must be the same calculation when the user gives the same explicit settings.
    The settings the user does not give therefore come from one table. Its values are SIESTA's defaults where
    the setting has the same meaning (LDA, 300 Ry, 300 K, DZP, 0.01 Ry, one Bohr magneton per atom as the
    starting moment of a spin-polarised run) and jsiesta's own for the SCF controls (tolerances, mixer).

Algorithm:
    ``USER_DEFAULTS`` maps a setting name to its default value. The SCF controls are taken from the field
    defaults of ``SCFConfig`` so that they are defined in one place only. ``SCFConfig``'s own defaults for the
    mesh cutoff (150 Ry) and the functional (PBE) are those of the low-level API used by the developer tests and
    differ from this table; the user-facing entry points always apply this table.

Invariants:
    - ``jax_siesta.io.parse_fdf`` and ``Calculation.from_structure`` read their defaults from ``USER_DEFAULTS``.
    - The table in ``docs/user_guide/python_interface.rst`` lists every key (checked by a test).

SIESTA Mapping:
    The default values of ``redata`` / ``siesta_options`` and of ``basis_specs``.
"""

from __future__ import annotations

from typing import Any

from jax_siesta.core.types import KB_HARTREE_PER_KELVIN, SCFConfig

_SCF = SCFConfig()

USER_DEFAULTS: dict[str, Any] = {
    "basis": "DZP",
    "energy_shift_ry": 0.01,
    "split_norm": 0.15,
    "split_norm_h": None,  # None: the value of split_norm
    "xc_functional": "LDA_PZ",
    "mesh_cutoff_ry": 300.0,
    "mesh_subdivisions": _SCF.mesh_subdivisions,
    "k_grid": (1, 1, 1),
    "k_shift": (0.0, 0.0, 0.0),
    "nspin": 1,
    "initial_moment_mub": 1.0,  # per atom along z, for nspin >= 2 when no moments are given
    "net_charge": 0.0,
    "slab_dipole_correction": _SCF.slab_dipole_correction,  # SIESTA's Slab.DipoleCorrection (default off)
    "external_field_v_ang": _SCF.external_field_v_ang,  # None: no field (SIESTA's ExternalElectricField)
    "electronic_temperature_k": 300.0,
    "occupation_function": _SCF.occupation_function,  # "fd": Fermi-Dirac (SIESTA's FD)
    "mp_order": _SCF.mp_order,  # Methfessel-Paxton order, used with occupation_function "mp" (SIESTA's default 1)
    "fixed_spin_moment": _SCF.fixed_spin_moment,  # None: the moment is free (SIESTA's Spin.Fix F)
    "mix_target": _SCF.mix_target,
    "mixer_variant": _SCF.mixer_variant,
    "mix_weight": _SCF.mix_weight,  # None: chosen from the system
    "mix_history": _SCF.mix_history,  # None: chosen from the system
    "kerker_q0sq_ry": _SCF.kerker_q0sq_ry,  # 0: no preconditioner (JSiesta.Mix.Kerker.q0sq)
    "kerker_floor": _SCF.kerker_floor,  # JSiesta.Mix.Kerker.Floor
    "grid_cell_sampling": _SCF.grid_cell_sampling,  # (): no sampling (SIESTA's Grid.CellSampling)
    "grid_cell_sampling_scf": _SCF.grid_cell_sampling_scf,  # True: averaged in the SCF (JSiesta.Grid.CellSampling.SCF)
    "eigensolver": _SCF.eigensolver,  # "auto": lowest states only (LAPACK subset) on a CPU from 1000 basis functions
    "eigenstates": _SCF.eigenstates,  # None: occupied + max(16, occupied / 4) (SIESTA's NumberOfEigenStates)
    "d_tol": _SCF.d_tol,
    "h_tol_ha": _SCF.h_tol_ha,
    "e_tol_ha": _SCF.e_tol_ha,
    "max_scf_iterations": _SCF.max_scf_iterations,
    "use_symmetry": _SCF.use_symmetry,
    "dispersion": _SCF.dispersion,
    "must_converge": True,
}

DEFAULT_TEMPERATURE_HA: float = USER_DEFAULTS["electronic_temperature_k"] * KB_HARTREE_PER_KELVIN


def default_scf_settings() -> dict[str, Any]:
    """``SCFConfig`` keyword arguments of the user-facing defaults that differ from ``SCFConfig``'s own.

    Theory:
        The SCF controls of the table are ``SCFConfig``'s field defaults; the physical settings (mesh cutoff,
        functional, temperature) are SIESTA's and must be passed explicitly.

    Algorithm:
        Reads ``USER_DEFAULTS``.

    Returns:
        Keyword arguments ``mesh_cutoff_ry``, ``xc_functional``, ``electronic_temp_ha``, ``mesh_criterion``
        (``"siesta"``) and ``mesh_subdivisions``.

    Invariants:
        ``SCFConfig(**default_scf_settings())`` is the configuration of an ``.fdf`` file without SCF keywords.

    SIESTA Mapping:
        ``MeshCutoff``, ``XC.Functional`` / ``XC.Authors`` and ``ElectronicTemperature`` defaults.
    """
    return {
        "mesh_cutoff_ry": float(USER_DEFAULTS["mesh_cutoff_ry"]),
        "xc_functional": str(USER_DEFAULTS["xc_functional"]),
        "electronic_temp_ha": DEFAULT_TEMPERATURE_HA,
        "mesh_criterion": "siesta",
        "mesh_subdivisions": int(USER_DEFAULTS["mesh_subdivisions"]),
    }


__all__ = ["DEFAULT_TEMPERATURE_HA", "USER_DEFAULTS", "default_scf_settings"]
