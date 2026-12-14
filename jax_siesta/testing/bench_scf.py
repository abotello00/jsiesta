#!/usr/bin/env python3
r"""Benchmark of the SCF solve path (eigensolver, density and energy-density matrices) on bulk silicon.

Theory:
    Times the parts of a self-consistent cycle that scale with the number of k-points and orbitals: the dense
    generalised eigenproblem per k-point and the back-transformation of the occupied states to the sparse density
    matrix :math:`D` and energy-density matrix :math:`E`, against the rest of an iteration (grid Hamiltonian,
    mixing). The physics is not changed by the benchmark; it records checksums of :math:`D`, :math:`E` and the
    eigenvalues so that two code versions can be compared.

Algorithm:
    One case per process (so that the peak resident memory, ``getrusage`` high-water mark, belongs to that case):
    bulk Si with ``examples/pseudos/Si.psml`` and a generated basis; ``a`` = 2 atoms DZP 6x6x6 (complex path,
    many k-points), ``b`` = 8 atoms (conventional cubic cell) DZP 2x2x2, ``c`` = 64 atoms (2x2x2 conventional
    cells) DZP at Gamma. ``run_scf`` is run twice with the same shapes: the first run includes the compilations,
    the second is the steady state. The compiled solve functions of ``jax_siesta.scf.driver`` are wrapped with
    ``block_until_ready`` timers and the SCF callback stamps the end of each iteration, so each iteration splits
    into solve and rest. Optionally the forces are evaluated once. Writes a JSON summary and, with ``--npz``, the
    final arrays (D, E, eigenvalues on the full k-mesh, Fermi level, energies, forces, stress).

    Usage::

        python -m jax_siesta.testing.bench_scf --case a --json out.json --npz out.npz
        python -m jax_siesta.testing.bench_scf --case a --time-reversal     # fold k / -k pairs (nspin 1, 2)

    Environment: ``JSIESTA_K_BATCH`` (k-points per chunk of the solve, see ``jax_siesta.scf.eigensolver``).

Invariants:
    - The eigenvalue checksum is always taken on the full Monkhorst-Pack mesh, so a run on a folded mesh is
      comparable with one on the full mesh.
    - Timings are wall-clock seconds on the machine that runs it; the JSON records the CPU count and the
      relevant thread variables.

SIESTA Mapping:
    None (development tool; the SIESTA counterparts of the timed stages are ``diagon`` and ``compute_dm``).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[2]

#: Compiled functions of ``jax_siesta.scf.driver`` that make up "the solve" (eigenproblem + D/E), timed per call.
#: Names absent in a version of the driver are skipped, so the same script times old and new code.
SOLVE_STAGE_NAMES = (
    "_solve_compiled",
    "_solve_states_compiled",
    "_states_compiled",
    "_density_from_states_compiled",
    "_dm_from_states_compiled",
    "_edm_from_states_compiled",
)
#: One-off set-up function timed separately (overlap transform).
SETUP_STAGE_NAMES = ("_overlap_transform_compiled",)

#: Cases: (cells per edge of the conventional cell or 0 for the primitive cell, basis, k-grid, mesh cutoff Ry).
CASES: dict[str, dict[str, Any]] = {
    "a": {"cells": 0, "basis": "DZP", "k_grid": (6, 6, 6), "mesh_cutoff_ry": 100.0},
    "b": {"cells": 1, "basis": "DZP", "k_grid": (2, 2, 2), "mesh_cutoff_ry": 100.0},
    "c": {"cells": 2, "basis": "DZP", "k_grid": (1, 1, 1), "mesh_cutoff_ry": 80.0},
}

A_SI_BOHR = 10.26


def _peak_rss_mib() -> float:
    """High-water mark of the resident memory of this process, MiB."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _silicon(cells: int) -> Any:
    """Diamond Si: primitive 2-atom cell for ``cells == 0``, else ``cells^3`` conventional 8-atom cells."""
    from jax_siesta.app.calculation import make_structure

    if cells == 0:
        a = A_SI_BOHR / 2.0
        cell = np.array([[0.0, a, a], [a, 0.0, a], [a, a, 0.0]])
        return make_structure(cell, ["Si", "Si"], [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], fractional=True,
                              units="Bohr")  # fmt: skip
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float64)
    conv = np.concatenate([base, base + 0.25], axis=0)
    frac = []
    for i in range(cells):
        for j in range(cells):
            for k in range(cells):
                frac.append((conv + np.array([i, j, k])) / cells)
    frac_arr = np.concatenate(frac, axis=0)
    # a small deterministic displacement so that the forces are not zero by symmetry
    frac_arr[0] += np.array([0.003, 0.001, -0.002]) / cells
    cell = np.eye(3) * A_SI_BOHR * cells
    return make_structure(cell, ["Si"] * len(frac_arr), frac_arr, fractional=True, units="Bohr")


def _wrap_stages(module: Any, names: tuple[str, ...], log: list[tuple[str, float, float]]) -> dict[str, Any]:
    """Replace ``module.<name>`` by a timer that blocks on the result; returns the originals."""
    originals: dict[str, Any] = {}
    for name in names:
        fn = getattr(module, name, None)
        if fn is None:
            continue
        originals[name] = fn

        def _timed(*args: Any, __fn: Any = fn, __name: str = name, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            out = jax.block_until_ready(__fn(*args, **kwargs))
            log.append((__name, t0, time.perf_counter()))
            return out

        setattr(module, name, _timed)
    return originals


def _checksum(x: Any) -> dict[str, float]:
    a = np.asarray(x)
    a = np.real(a) if not np.iscomplexobj(a) else a
    return {"sum": float(np.sum(a).real), "sum_abs": float(np.sum(np.abs(a))), "l2": float(np.linalg.norm(a))}


def run_benchmark(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run one benchmark case and collect its timings, memory and results.

    Theory:
        See the module docstring: the timed stages are the dense eigenproblem and the density/energy-density
        matrices; the results are those of an unchanged SCF.

    Algorithm:
        Builds the case, wraps the compiled solve functions of the driver with timers, runs ``run_scf``
        ``args.repeat`` times, then the band energies on the full mesh and (unless ``--no-forces``) the forces.

    Parameters:
        args: Parsed command-line options (see ``main``).

    Returns:
        ``(summary, arrays)``: the JSON-serialisable summary and the final arrays.

    Invariants:
        The same physical system and settings for every code version, so summaries and arrays are comparable.

    SIESTA Mapping:
        None.
    """
    from jax_siesta.app.basis import build_species
    from jax_siesta.core.types import KB_HARTREE_PER_KELVIN, SCFConfig
    from jax_siesta.grid.mesh import choose_mesh_dimensions
    from jax_siesta.integrals.two_center import TwoCenterEvaluator
    from jax_siesta.observables.bands import band_energies
    from jax_siesta.observables.forces import StaticObservableEvaluator
    import jax_siesta.scf.driver as drv
    from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern

    case = dict(CASES[args.case])
    if args.basis:
        case["basis"] = args.basis
    if args.k_grid:
        case["k_grid"] = tuple(int(x) for x in args.k_grid)
    if args.mesh_cutoff:
        case["mesh_cutoff_ry"] = float(args.mesh_cutoff)
    ks = [float(x) for x in args.k_shift] if args.k_shift else [0.0, 0.0, 0.0]
    k_shift = (ks[0], ks[1], ks[2])
    t0 = time.perf_counter()
    structure = _silicon(case["cells"])
    if args.nspin == 2:
        from dataclasses import replace

        structure = replace(structure, initial_moments=np.full((structure.n_atoms, 3), [0.0, 0.0, 0.5]))
    species, _ = build_species("Si", ROOT / "examples" / "pseudos" / "Si.psml", basis=case["basis"], xc="LDA")
    config = SCFConfig(
        nspin=args.nspin, xc_functional="LDA", mesh_cutoff_ry=case["mesh_cutoff_ry"],
        electronic_temp_ha=args.temperature_k * KB_HARTREE_PER_KELVIN, max_scf_iterations=args.max_iter,
    )  # fmt: skip
    basis = PSMLBasisLoader().build_basis(structure, {"Si": species}, include_soc_projectors=False)
    pattern = build_sparse_pattern(structure, basis)
    full_mesh = drv.build_monkhorst_pack_mesh(case["k_grid"], k_shift)
    kmesh = full_mesh
    if args.time_reversal:
        kmesh = drv.build_monkhorst_pack_mesh(case["k_grid"], k_shift, time_reversal=True)
    mesh_shape = choose_mesh_dimensions(structure.cell, config.mesh_cutoff_ry, criterion=config.mesh_criterion)
    two_center = TwoCenterEvaluator().evaluate(structure, basis, pattern, config)
    jax.block_until_ready(two_center.overlap)
    setup_s = time.perf_counter() - t0
    rss_setup = _peak_rss_mib()

    stage_log: list[tuple[str, float, float]] = []
    _wrap_stages(drv, SOLVE_STAGE_NAMES + SETUP_STAGE_NAMES, stage_log)

    runs: list[dict[str, Any]] = []
    state = None
    for i_run in range(args.repeat):
        stage_log.clear()
        stamps: list[float] = []
        t_start = time.perf_counter()
        state, _ = drv.run_scf(
            structure, basis, pattern, two_center, kmesh, config, mesh_shape=mesh_shape,
            callback=lambda _rec: stamps.append(time.perf_counter()),
        )  # fmt: skip
        jax.block_until_ready(state.edm_out)
        t_end = time.perf_counter()
        windows = [t_start, *stamps]
        per_iter = []
        for a, b in zip(windows[:-1], windows[1:], strict=True):
            solve = sum(e - s for n, s, e in stage_log if n in SOLVE_STAGE_NAMES and s >= a and e <= b)
            per_iter.append({"wall_s": b - a, "solve_s": solve, "rest_s": b - a - solve})
        tail = sum(e - s for n, s, e in stage_log if n in SOLVE_STAGE_NAMES and s >= windows[-1])
        solve_calls = [e - s for n, s, e in stage_log if n in SOLVE_STAGE_NAMES]
        steady = per_iter[1:] if len(per_iter) > 1 else per_iter
        runs.append({
            "run": i_run,
            "total_s": t_end - t_start,
            "n_iterations": len(stamps),
            "converged": bool(state.converged),
            "outcome": state.outcome,
            "first_iteration_window_s": per_iter[0]["wall_s"] if per_iter else None,
            "first_solve_call_s": solve_calls[0] if solve_calls else None,
            "overlap_transform_s": sum(e - s for n, s, e in stage_log if n in SETUP_STAGE_NAMES),
            "post_loop_solve_s": tail,
            "iter_wall_median_s": float(np.median([r["wall_s"] for r in steady])),
            "iter_solve_median_s": float(np.median([r["solve_s"] for r in steady])),
            "iter_rest_median_s": float(np.median([r["rest_s"] for r in steady])),
            "iter_solve_mean_s": float(np.mean([r["solve_s"] for r in steady])),
            "solve_calls": len(solve_calls),
            "per_iteration": per_iter,
            "peak_rss_mib_after": _peak_rss_mib(),
        })
    assert state is not None

    arrays: dict[str, np.ndarray] = {
        "dm": np.asarray(state.dm_out),
        "edm": np.asarray(state.edm_out),
        "h": np.asarray(state.h_sparse),
        "fermi_ha": np.asarray(state.fermi_level_ha),
        "last_scf_free_e_ha": np.asarray(state.last_scf_free_e_ha),
        "entropy_ha": np.asarray(state.entropy_ha),
    }
    t_eig = time.perf_counter()
    eig = band_energies(state.h_sparse, two_center.overlap, pattern, full_mesh.kpoints_frac, config.nspin)
    eig_s = time.perf_counter() - t_eig
    arrays["eigenvalues_full_mesh"] = np.asarray(eig)
    rss_bands = _peak_rss_mib()
    forces_s = None
    if not args.no_forces:
        t_f = time.perf_counter()
        obs = StaticObservableEvaluator().evaluate(
            structure, basis, pattern, two_center, kmesh, state, config, mesh_shape=mesh_shape
        )
        jax.block_until_ready(obs.forces_ha_per_bohr)
        forces_s = time.perf_counter() - t_f
        arrays["forces"] = np.asarray(obs.forces_ha_per_bohr)
        arrays["stress"] = np.asarray(obs.stress_ha_per_bohr3)
        arrays["free_energy_ha"] = np.asarray(obs.final_post_scf_free_e_ha)
        arrays["total_energy_ha"] = np.asarray(obs.total_energy_ha)
    summary = {
        "case": args.case,
        "settings": {**{k: (list(v) if isinstance(v, tuple) else v) for k, v in case.items()},
                     "nspin": args.nspin, "k_shift": list(k_shift), "time_reversal": bool(args.time_reversal),
                     "temperature_k": args.temperature_k},  # fmt: skip
        "system": {"n_atoms": int(structure.n_atoms), "n_orb": int(pattern.n_orb), "n_edges": int(pattern.n_edges),
                   "n_k": int(kmesh.n_k), "n_k_full": int(full_mesh.n_k), "mesh_shape": [int(x) for x in mesh_shape]},
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count(), "device": str(jax.devices()[0]),
                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"), "XLA_FLAGS": os.environ.get("XLA_FLAGS"),
                    "JSIESTA_K_BATCH": os.environ.get("JSIESTA_K_BATCH")},
        "setup_s": setup_s,
        "runs": runs,
        "bands_full_mesh_s": eig_s,
        "forces_s": forces_s,
        "peak_rss_mib": {"after_setup": rss_setup, "after_scf_runs": runs[-1]["peak_rss_mib_after"],
                         "after_bands": rss_bands, "final": _peak_rss_mib()},
        "results": {
            "fermi_ha": float(arrays["fermi_ha"]),
            "last_scf_free_e_ha": float(arrays["last_scf_free_e_ha"]),
            "free_energy_ha": float(arrays["free_energy_ha"]) if "free_energy_ha" in arrays else None,
            "checksum_dm": _checksum(arrays["dm"]),
            "checksum_edm": _checksum(arrays["edm"]),
            "checksum_eigenvalues": _checksum(arrays["eigenvalues_full_mesh"]),
            "checksum_forces": _checksum(arrays["forces"]) if "forces" in arrays else None,
        },
    }
    return summary, arrays


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Theory:
        See the module docstring.

    Algorithm:
        Parses the options, runs ``run_benchmark`` once and writes the JSON (stdout or ``--json``) and the arrays
        (``--npz``).

    Parameters:
        argv: Arguments (default ``sys.argv[1:]``).

    Returns:
        Exit code 0.

    Invariants:
        One case per process.

    SIESTA Mapping:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--case", choices=sorted(CASES), default="a")
    p.add_argument("--basis", default=None, help="basis size (default: that of the case)")
    p.add_argument("--k-grid", nargs=3, type=int, default=None)
    p.add_argument("--k-shift", nargs=3, type=float, default=None)
    p.add_argument("--mesh-cutoff", type=float, default=None, help="Ry")
    p.add_argument("--nspin", type=int, default=1, choices=(1, 2))
    p.add_argument("--temperature-k", type=float, default=300.0)
    p.add_argument("--max-iter", type=int, default=60)
    p.add_argument("--repeat", type=int, default=2, help="SCF runs with the same shapes (first one compiles)")
    p.add_argument("--time-reversal", action="store_true", help="fold k / -k pairs of the mesh")
    p.add_argument("--no-forces", action="store_true")
    p.add_argument("--json", default=None)
    p.add_argument("--npz", default=None)
    args = p.parse_args(argv)
    summary, arrays = run_benchmark(args)
    text = json.dumps(summary, indent=1)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if args.npz:
        np.savez(args.npz, **arrays)  # type: ignore[arg-type]
    short = {k: summary["runs"][-1][k] for k in ("n_iterations", "iter_solve_median_s", "iter_rest_median_s")}
    print(json.dumps({"case": args.case, **short, "first_run_s": summary["runs"][0]["total_s"],
                      "peak_rss_mib": summary["peak_rss_mib"]["final"]}), file=sys.stderr)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
