#!/usr/bin/env python3
r"""Benchmark of the set-up cost and memory per stage against system size.

Theory:
    The cost of a geometry before the first SCF iteration is set-up work whose scaling with the number of atoms
    :math:`N` decides the largest system a machine can run: the sparse pattern (orbital pairs within the sum of the
    radii, ideally :math:`O(N)`), the two-centre integrals (:math:`O(N)`), the grid plan (orbital values on the mesh
    points inside their spheres, :math:`O(N)` in time and memory at fixed mesh spacing), and the mesh kernels
    ``rhoofd`` and ``vmat`` (:math:`O(N)` per call). The benchmark measures each stage on its own so that an
    exponent above one points at the stage that causes it. Nothing in the physics is changed; checksums of the
    pattern, the mesh density, the potential matrix and the SCF energy let two code versions be compared.

Algorithm:
    One system per process (the memory high-water mark belongs to that system). Stages, in order: species and
    basis generation; sparse pattern; two-centre integrals; grid plan with the first ``rhoofd`` (the plan is built
    by the first mesh call of a geometry); one ``rhoofd``, one ``vmat`` (plan cached); one Hartree (FFT Poisson)
    and exchange-correlation evaluation (compiled, timed on the second call); optionally ``run_scf`` at Gamma
    twice with the same shapes, of which the second run gives the time per steady iteration. For each stage the
    wall time, the resident memory before and after and the peak resident memory during the stage (``VmHWM`` of
    ``/proc/self/status``, reset before the stage by writing ``5`` to ``/proc/self/clear_refs``; Linux) are
    recorded. The plan build is the first mesh call minus a cached ``rhoofd``.

    Systems: ``si`` (diamond Si, ``n`` = 8 k^3 atoms in k^3 conventional cells), ``si_slab`` (the same with the
    third cell vector doubled: half of the cell is vacuum), ``water`` (``n`` = m^3 molecules on a cubic lattice at
    1 g/cm^3 with random orientations, fixed seed), ``water_molecules`` (the same molecules as an isolated cluster,
    ``pbc=False``, 4 Angstrom of vacuum on each side).

    Usage::

        python -m jax_siesta.testing.bench_setup --system si --n 64 --basis DZP --json si64.json
        python -m jax_siesta.testing.bench_setup --fit si8.json si64.json si216.json   # table and exponents

Invariants:
    - The same system, basis and mesh for every code version, so checksums and arrays are comparable.
    - Timings are wall-clock seconds; the JSON records the machine, the thread variables and the library path.

SIESTA Mapping:
    None (development tool; the SIESTA counterparts of the stages are ``hsparse``, ``overlap``/``kinefsm``,
    ``meshsubs`` and ``rhoofd``/``vmat``).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import sys
import time
from typing import Any, Callable

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[2]
PSEUDO_DIR = ROOT / "examples" / "pseudos"
A_SI_BOHR = 10.26
ANG = 1.0 / 0.529177210903
#: Size of the dense atom-pair block table up to which the C++ grid plan keeps its fast atom-block path
#: (``n_atoms^2 * n_shifts``, ``cpp/src/grid_ffi.cpp`` before the hashed table).
DENSE_BLOCK_TABLE_LIMIT = 64_000_000


def _status_kib(field: str) -> int:
    """A ``kB`` field of ``/proc/self/status`` (``VmRSS``, ``VmHWM``), or 0 when unavailable."""
    try:
        text = Path("/proc/self/status").read_text()
    except OSError:
        return 0
    m = re.search(rf"^{field}:\s+(\d+)\s+kB", text, flags=re.M)
    return int(m.group(1)) if m else 0


def _reset_peak() -> bool:
    """Reset the resident high-water mark of this process (Linux ``clear_refs``); False if not possible."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


class StageRecorder:
    r"""Wall time and resident memory of consecutive stages of one process.

    Theory:
        The peak resident memory of a stage is the high-water mark between its start and its end; resetting the
        mark at the start of each stage separates the stages (the kernel keeps one mark per process).

    Algorithm:
        ``run(name, fn)`` reads ``VmRSS``, resets ``VmHWM``, calls ``fn``, blocks on JAX results, and reads
        ``VmHWM`` and ``VmRSS`` again.

    Invariants:
        ``peak_mib >= max(rss_before_mib, rss_after_mib)`` when the reset works (``peak_reset`` true).

    SIESTA Mapping:
        SIESTA's ``timer`` and ``memory`` reports, per stage.
    """

    def __init__(self) -> None:
        self.stages: dict[str, dict[str, float | bool]] = {}

    def run(self, name: str, fn: Callable[[], Any]) -> Any:
        """Run ``fn`` as stage ``name``; returns its result.

        Theory:
            See the class docstring.

        Algorithm:
            Memory before, reset of the mark, timed call with ``jax.block_until_ready``, mark and memory after.

        Parameters:
            name: Stage name (key of the record).
            fn: Callable without arguments.

        Returns:
            The result of ``fn``.

        Invariants:
            One record per name; a repeated name overwrites.

        SIESTA Mapping:
            None.
        """
        rss0 = _status_kib("VmRSS")
        ok = _reset_peak()
        t0 = time.perf_counter()
        out = fn()
        out = jax.block_until_ready(out)
        dt = time.perf_counter() - t0
        hwm = _status_kib("VmHWM")
        rss1 = _status_kib("VmRSS")
        self.stages[name] = {
            "time_s": dt,
            "rss_before_mib": rss0 / 1024.0,
            "rss_after_mib": rss1 / 1024.0,
            "peak_mib": hwm / 1024.0,
            "peak_increment_mib": (hwm - rss0) / 1024.0,
            "peak_reset": ok,
        }
        print(f"[bench_setup] {name:<22s} {dt:9.3f} s  peak {hwm / 1024.0:8.1f} MiB  "
              f"(+{(hwm - rss0) / 1024.0:7.1f})  after {rss1 / 1024.0:8.1f} MiB", file=sys.stderr, flush=True)  # fmt: skip
        return out


def silicon(n_atoms: int, slab: bool = False) -> Any:
    r"""Diamond Si with ``n_atoms = 8 k^3`` atoms (``k^3`` conventional cells); ``slab`` doubles the third vector.

    Theory:
        Bulk diamond silicon at a = 10.26 Bohr, the homogeneous case; with ``slab`` the atoms fill half of the cell
        along the third axis and the rest is vacuum (an inhomogeneous case with empty mesh points).

    Algorithm:
        Conventional 8-atom cell repeated ``k`` times along each axis; atom 0 displaced slightly so that forces
        do not vanish by symmetry.

    Parameters:
        n_atoms: Number of atoms, ``8 k^3``.
        slab: Double the third cell vector.

    Returns:
        ``Structure``.

    Invariants:
        Deterministic.

    SIESTA Mapping:
        None.
    """
    from jax_siesta.app.calculation import make_structure

    k = round((n_atoms / 8) ** (1.0 / 3.0))
    if 8 * k**3 != n_atoms:
        raise ValueError(f"si needs n = 8 k^3 atoms, got {n_atoms}")
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float64)
    conv = np.concatenate([base, base + 0.25], axis=0)
    frac = np.concatenate([(conv + np.array([i, j, m])) / k for i in range(k) for j in range(k) for m in range(k)])
    frac[0] += np.array([0.003, 0.001, -0.002]) / k
    cell = np.eye(3) * A_SI_BOHR * k
    if slab:
        cell[2, 2] *= 2.0
        frac[:, 2] *= 0.5
    return make_structure(cell, ["Si"] * len(frac), frac, fractional=True, units="Bohr")


def water_box(n_molecules: int, seed: int = 7) -> Any:
    r"""Box of ``n_molecules = m^3`` water molecules at 1 g/cm^3 with random orientations.

    Theory:
        An inhomogeneous system with two species of different radii: molecules on a cubic lattice of spacing
        3.104 Angstrom (1 g/cm^3), O-H 0.9572 Angstrom, H-O-H 104.52 degrees.

    Algorithm:
        One molecule per lattice site, rotated by a random rotation (QR of a Gaussian matrix, fixed seed).

    Parameters:
        n_molecules: Number of molecules, ``m^3``.
        seed: Seed of the orientations.

    Returns:
        ``Structure`` with species ``O`` and ``H``.

    Invariants:
        Deterministic for a given seed.

    SIESTA Mapping:
        None.
    """
    from jax_siesta.app.calculation import make_structure

    m = round(n_molecules ** (1.0 / 3.0))
    if m**3 != n_molecules:
        raise ValueError(f"water needs n = m^3 molecules, got {n_molecules}")
    spacing = 3.104
    r_oh, ang = 0.9572, math.radians(104.52)
    local = np.array([[0.0, 0.0, 0.0],
                      [r_oh * math.sin(ang / 2), 0.0, r_oh * math.cos(ang / 2)],
                      [-r_oh * math.sin(ang / 2), 0.0, r_oh * math.cos(ang / 2)]])  # fmt: skip
    rng = np.random.default_rng(seed)
    symbols: list[str] = []
    pos: list[np.ndarray] = []
    for i in range(m):
        for j in range(m):
            for k in range(m):
                q, r = np.linalg.qr(rng.normal(size=(3, 3)))
                q = q * np.sign(np.diag(r))
                centre = (np.array([i, j, k]) + 0.5) * spacing
                for s, x in zip(("O", "H", "H"), local, strict=True):
                    symbols.append(s)
                    pos.append(centre + q @ x)
    cell = np.eye(3) * spacing * m
    return make_structure(cell, symbols, np.array(pos), fractional=False, units="Ang")


def _thread_scan(
    counts: list[int] | None,
    dm: jax.Array,
    rho: jax.Array,
    pos: jax.Array,
    cell: jax.Array,
    packed: dict[str, jax.Array],
    mesh_shape: tuple[int, int, int],
    n_edges: int,
    rec: StageRecorder,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Median time of ``rhoofd``, ``vmat`` and the ``dfscf`` backward per ``OMP_NUM_THREADS`` and their deviations.

    The C++ kernels read ``OMP_NUM_THREADS`` at every call, so one process (one cached plan) serves all counts.
    Deviations are against the first count of the list (max abs difference, and whether bitwise equal); the results
    at that count go into ``arrays`` (``scan_<kernel>_<i>``).
    """
    if not counts:
        return {}
    from jax_siesta.grid.mesh import rhoofd_differentiable, vmat_differentiable
    import jax.numpy as jnp

    def _rho() -> jax.Array:
        return rhoofd_differentiable(dm, pos, cell, packed, mesh_shape, 1)

    def _vmat() -> jax.Array:
        return vmat_differentiable(rho, pos, cell, packed, n_edges, 1)

    weight = jnp.cos(jnp.arange(rho.size, dtype=jnp.float64) * 1e-3).reshape(rho.shape)

    def _dfscf() -> tuple[jax.Array, ...]:
        _, pull = jax.vjp(lambda d, p, c: rhoofd_differentiable(d, p, c, packed, mesh_shape, 1), dm, pos, cell)
        return pull(weight)

    rec.run("gradient_plan_and_dfscf", _dfscf)  # builds the plan with orbital gradients
    old = os.environ.get("OMP_NUM_THREADS")
    out: dict[str, Any] = {}
    ref: dict[str, list[np.ndarray]] = {}
    try:
        for nt in counts:
            os.environ["OMP_NUM_THREADS"] = str(nt)
            row: dict[str, Any] = {}
            for name, fn in (("rhoofd", _rho), ("vmat", _vmat), ("dfscf", _dfscf)):
                times, res = [], None
                for _ in range(3):
                    t0 = time.perf_counter()
                    res = jax.block_until_ready(fn())
                    times.append(time.perf_counter() - t0)
                arrs = [np.asarray(x) for x in (res if isinstance(res, tuple) else (res,))]
                if name not in ref:
                    ref[name] = arrs
                    arrays.update({f"scan_{name}_{i}": a for i, a in enumerate(arrs)})
                row[f"{name}_s"] = float(np.median(times))
                row[f"{name}_max_abs_diff"] = float(max(np.max(np.abs(a - b)) for a, b in zip(arrs, ref[name], strict=True)))
                row[f"{name}_bitwise"] = bool(all(np.array_equal(a, b) for a, b in zip(arrs, ref[name], strict=True)))
            out[str(nt)] = row
            print(f"[bench_setup] threads {nt}: {row}", file=sys.stderr, flush=True)
    finally:
        if old is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = old
    return out


def run_benchmark(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run the stages for one system and collect timings, memory, sizes and checksums.

    Theory:
        See the module docstring.

    Algorithm:
        Builds the system, then runs the stages through a ``StageRecorder``; the SCF stage is skipped with
        ``--no-scf``.

    Parameters:
        args: Parsed command-line options (see ``main``).

    Returns:
        ``(summary, arrays)``: the JSON-serialisable summary and arrays for an exact comparison of versions.

    Invariants:
        The arrays depend only on the system, the basis, the mesh and the code version.

    SIESTA Mapping:
        None.
    """
    from jax_siesta.app.basis import build_species
    from jax_siesta.core.types import KB_HARTREE_PER_KELVIN, SCFConfig
    from jax_siesta.grid.mesh import (
        GridOps,
        _pack_basis_grid_buffers,
        _pack_na_buffers,
        choose_mesh_dimensions,
        neutral_atom_grid_differentiable,
        rhoofd_differentiable,
        vmat_differentiable,
    )
    from jax_siesta.integrals.two_center import TwoCenterEvaluator
    import jax_siesta.scf.driver as drv
    from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern
    from jax_siesta.xc.functional import LibxcFFIEvaluator
    import jax.numpy as jnp

    rec = StageRecorder()
    rss_start = _status_kib("VmRSS") / 1024.0
    load_start = list(os.getloadavg())
    if args.system in ("si", "si_slab"):
        structure = silicon(args.n, slab=args.system == "si_slab")
        labels = ["Si"]
    elif args.system == "water":
        structure = water_box(args.n)
        labels = ["O", "H"]
    elif args.system == "water_molecules":
        # the same molecules as the water box, as an isolated cluster in a box 8 Angstrom larger, pbc=False
        box = water_box(args.n)
        cell = np.asarray(box.cell) + np.eye(3) * (8.0 / 0.529177210903)
        structure = replace(box, cell=jnp.asarray(cell), positions=box.positions + 4.0 / 0.529177210903,
                            pbc=(False, False, False))  # fmt: skip
        labels = ["O", "H"]
    else:
        raise ValueError(args.system)
    config = SCFConfig(
        nspin=1, xc_functional="LDA", mesh_cutoff_ry=float(args.mesh_cutoff),
        electronic_temp_ha=300.0 * KB_HARTREE_PER_KELVIN, max_scf_iterations=int(args.scf_iterations),
    )  # fmt: skip

    def _species_and_basis() -> Any:
        sp = {lab: build_species(lab, PSEUDO_DIR / f"{lab}.psml", basis=args.basis, xc="LDA")[0] for lab in labels}
        return PSMLBasisLoader().build_basis(structure, sp, include_soc_projectors=False)

    basis = rec.run("species_basis", _species_and_basis)
    pattern = rec.run("sparse_pattern", lambda: build_sparse_pattern(structure, basis))
    two_center = rec.run("two_center", lambda: TwoCenterEvaluator().evaluate(structure, basis, pattern, config))
    mesh_shape = choose_mesh_dimensions(structure.cell, config.mesh_cutoff_ry, criterion=config.mesh_criterion)
    packed = _pack_basis_grid_buffers(basis, pattern)
    dm = (0.1 * jnp.asarray(two_center.overlap)).reshape(1, -1)
    pos, cell = structure.positions, structure.cell

    def _rho() -> jax.Array:
        return rhoofd_differentiable(dm, pos, cell, packed, mesh_shape, 1)

    rho0 = rec.run("grid_plan_and_rhoofd", _rho)
    rho = rec.run("rhoofd", _rho)
    vmat = rec.run("vmat", lambda: vmat_differentiable(rho, pos, cell, packed, pattern.n_edges, 1))
    na_packed = _pack_na_buffers(structure, basis)
    rho_na, v_na, rho_core = rec.run(
        "neutral_atom_grid", lambda: neutral_atom_grid_differentiable(pos, cell, na_packed, mesh_shape)
    )
    xc_eval = LibxcFFIEvaluator("LDA")

    @jax.jit
    def _poisson_xc(rho_g: jax.Array, c: jax.Array, r_na: jax.Array, r_core: jax.Array) -> tuple[jax.Array, ...]:
        v_h, e_h, _ = GridOps().hartree_potential(rho_g[0] - r_na, c)
        e_xc, v_xc, _ = xc_eval.evaluate(rho_g, c, 1, r_core, compute_stress=False)
        return v_h, e_h, e_xc, v_xc

    rec.run("poisson_xc_compile", lambda: _poisson_xc(rho, cell, rho_na, rho_core))
    v_h, e_h, e_xc, _ = rec.run("poisson_xc", lambda: _poisson_xc(rho, cell, rho_na, rho_core))

    scan_arrays: dict[str, np.ndarray] = {}
    thread_scan = _thread_scan(
        args.thread_scan, dm, rho, pos, cell, packed, mesh_shape, pattern.n_edges, rec, scan_arrays
    )
    scf: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {**scan_arrays,
        "src_orb": np.asarray(pattern.src_orb), "dst_unit_orb": np.asarray(pattern.dst_unit_orb),
        "edge_cell_idx": np.asarray(pattern.edge_cell_idx), "cell_shifts": np.asarray(pattern.cell_shifts),
        "transpose_edge_idx": np.asarray(pattern.transpose_edge_idx), "row_ptr": np.asarray(pattern.row_ptr),
        "edge_vectors": np.asarray(pattern.edge_vectors), "rho": np.asarray(rho), "vmat": np.asarray(vmat),
        "overlap": np.asarray(two_center.overlap),
    }  # fmt: skip
    if not args.no_scf:
        kmesh = drv.build_monkhorst_pack_mesh((1, 1, 1), (0.0, 0.0, 0.0))
        runs: list[dict[str, Any]] = []
        for i_run in range(2):
            stamps: list[float] = []

            def _scf(stamps: list[float] = stamps) -> Any:
                st, _ = drv.run_scf(
                    structure, basis, pattern, two_center, kmesh, config, mesh_shape=mesh_shape,
                    callback=lambda _r: stamps.append(time.perf_counter()),
                )  # fmt: skip
                return st

            t0 = time.perf_counter()
            state = rec.run(f"scf_run{i_run}", _scf)
            windows = [t0, *stamps]
            iters = [b - a for a, b in zip(windows[:-1], windows[1:], strict=True)]
            runs.append({"iterations_s": iters, "n_iterations": len(iters)})
        steady = runs[1]["iterations_s"][1:] or runs[1]["iterations_s"]
        scf = {"runs": runs, "steady_iteration_s": float(np.median(steady)),
               "free_e_ha": float(state.last_scf_free_e_ha)}  # fmt: skip
        arrays["scf_dm"] = np.asarray(state.dm_out)
        arrays["scf_h"] = np.asarray(state.h_sparse)

    n_shifts = int(pattern.n_super_cells)
    block_table = int(structure.n_atoms) ** 2 * n_shifts
    summary = {
        "system": args.system, "n": int(args.n), "basis": args.basis, "mesh_cutoff_ry": float(args.mesh_cutoff),
        "sizes": {"n_atoms": int(structure.n_atoms), "n_orbitals": int(pattern.n_orb),
                  "n_edges": int(pattern.n_edges), "n_shifts": n_shifts, "nsc": list(pattern.nsc),
                  "mesh_shape": [int(x) for x in mesh_shape], "n_mesh": int(np.prod(mesh_shape)),
                  "dense_block_table_entries": block_table,
                  "dense_block_table_fits": block_table <= DENSE_BLOCK_TABLE_LIMIT},
        "stages": rec.stages,
        "scf": scf,
        "thread_scan": thread_scan,
        "rss_start_mib": rss_start,
        "load_average": {"start": load_start, "end": list(os.getloadavg())},
        "peak_rss_mib": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0,
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count(), "processor": platform.processor(),
                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                    "JSIESTA_FFI_LIB": os.environ.get("JSIESTA_FFI_LIB")},
        "checksums": {
            "pattern_edges": int(pattern.n_edges),
            "pattern_key_sum": int(np.sum(arrays["src_orb"].astype(np.int64) * 1_000_003
                                          + arrays["dst_unit_orb"] * 1009 + arrays["edge_cell_idx"])),
            "rho_sum": float(np.sum(arrays["rho"])), "rho_l2": float(np.linalg.norm(arrays["rho"])),
            "rho_first_vs_cached_max_abs": float(np.max(np.abs(np.asarray(rho0) - arrays["rho"]))),
            "vmat_sum": float(np.sum(arrays["vmat"])), "vmat_l2": float(np.linalg.norm(arrays["vmat"])),
            "e_hartree_ha": float(e_h), "e_xc_ha": float(e_xc),
        },  # fmt: skip
    }
    del v_h
    return summary, arrays


def fit_exponents(paths: list[str]) -> dict[str, Any]:
    r"""Table of stage times and peaks against the number of atoms, with fitted exponents.

    Theory:
        For a cost :math:`c N^p` the exponent is the slope of :math:`\log c` against :math:`\log N`; a least-squares
        fit over the sizes gives :math:`p` per stage (time and peak memory increment).

    Algorithm:
        Reads the JSON summaries, groups them by system, basis and mesh cutoff, sorts by atom count and fits
        ``log(value)`` against ``log(n_atoms)`` with ``numpy.polyfit`` (values below 1 ms or 1 MiB are left out).

    Parameters:
        paths: JSON files written by this module.

    Returns:
        A dict per group with ``n_atoms`` and ``stages``; each stage holds ``time_s``, ``peak_increment_mib``,
        ``time_exponent`` and ``memory_exponent``.

    Invariants:
        Exponents are ``None`` when fewer than two usable sizes exist.

    SIESTA Mapping:
        None.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for p in paths:
        s = json.loads(Path(p).read_text())
        key = f"{s['system']}/{s['basis']}/{s['mesh_cutoff_ry']:g}Ry"
        groups.setdefault(key, []).append(s)
    out: dict[str, Any] = {}
    for key, runs in groups.items():
        runs.sort(key=lambda s: s["sizes"]["n_atoms"])
        n = np.array([s["sizes"]["n_atoms"] for s in runs], dtype=np.float64)
        stage_names = [k for k in runs[-1]["stages"]]
        stages: dict[str, Any] = {}
        for name in stage_names:
            t = np.array([s["stages"].get(name, {}).get("time_s", np.nan) for s in runs], dtype=np.float64)
            m = np.array([s["stages"].get(name, {}).get("peak_increment_mib", np.nan) for s in runs], dtype=np.float64)

            def _fit(y: np.ndarray, floor: float) -> float | None:
                ok = np.isfinite(y) & (y > floor)
                if np.count_nonzero(ok) < 2:
                    return None
                return float(np.polyfit(np.log(n[ok]), np.log(y[ok]), 1)[0])

            stages[name] = {"time_s": t.tolist(), "peak_increment_mib": m.tolist(),
                            "peak_mib": [s["stages"].get(name, {}).get("peak_mib") for s in runs],
                            "time_exponent": _fit(t, 1e-3), "memory_exponent": _fit(m, 1.0)}  # fmt: skip
        if all(s.get("scf") for s in runs):
            it = np.array([s["scf"]["steady_iteration_s"] for s in runs])
            stages["scf_iteration_steady"] = {"time_s": it.tolist(), "time_exponent": (
                float(np.polyfit(np.log(n), np.log(it), 1)[0]) if len(n) > 1 else None)}  # fmt: skip
        out[key] = {"n_atoms": n.astype(int).tolist(), "n_edges": [s["sizes"]["n_edges"] for s in runs],
                    "mesh": [s["sizes"]["n_mesh"] for s in runs],
                    "peak_rss_mib": [s["peak_rss_mib"] for s in runs], "stages": stages}  # fmt: skip
    return out


def _print_fit(fit: dict[str, Any]) -> None:
    """Plain-text table of ``fit_exponents``."""
    for key, g in fit.items():
        print(f"== {key}: N = {g['n_atoms']}, edges = {g['n_edges']}, mesh points = {g['mesh']}, "
              f"process peak MiB = {[round(x) for x in g['peak_rss_mib']]}")  # fmt: skip
        for name, s in g["stages"].items():
            ts = " ".join(f"{x:8.3f}" for x in s["time_s"])
            ms = " ".join(f"{x:8.0f}" for x in s.get("peak_increment_mib", []))
            te = s.get("time_exponent")
            me = s.get("memory_exponent")
            print(f"  {name:<22s} t[s] {ts} | p={te if te is None else round(te, 2)}   "
                  f"dPeak[MiB] {ms} | q={me if me is None else round(me, 2)}")  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Theory:
        See the module docstring.

    Algorithm:
        With ``--fit`` prints (and with ``--json`` writes) the table of several summaries; otherwise runs one
        system and writes its summary (``--json``) and arrays (``--npz``).

    Parameters:
        argv: Arguments (default ``sys.argv[1:]``).

    Returns:
        Exit code 0.

    Invariants:
        One system per process.

    SIESTA Mapping:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--system", choices=("si", "si_slab", "water", "water_molecules"), default="si")
    p.add_argument("--n", type=int, default=8, help="atoms (si: 8 k^3) or molecules (water: m^3)")
    p.add_argument("--basis", default="SZ")
    p.add_argument("--mesh-cutoff", type=float, default=100.0, help="Ry")
    p.add_argument("--scf-iterations", type=int, default=3)
    p.add_argument("--no-scf", action="store_true")
    p.add_argument("--thread-scan", nargs="+", type=int, default=None,
                   help="time rhoofd, vmat and dfscf at these OMP_NUM_THREADS values (first is the reference)")
    p.add_argument("--json", default=None)
    p.add_argument("--npz", default=None)
    p.add_argument("--fit", nargs="+", default=None, help="summaries to tabulate and fit instead of running")
    args = p.parse_args(argv)
    if args.fit:
        fit = fit_exponents(args.fit)
        _print_fit(fit)
        if args.json:
            Path(args.json).write_text(json.dumps(fit, indent=1) + "\n", encoding="utf-8")
        return 0
    summary, arrays = run_benchmark(args)
    text = json.dumps(summary, indent=1)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if args.npz:
        np.savez(args.npz, **arrays)  # type: ignore[arg-type]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
