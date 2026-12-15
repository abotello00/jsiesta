#!/usr/bin/env python3
r"""Benchmark of the SCF solve stage per sub-stage against system size: time and peak memory.

Theory:
    One SCF iteration solves :math:`H(\mathbf{k}) C = S(\mathbf{k}) C \varepsilon` at every k-point and builds the
    density matrix :math:`D` (and, once after the loop, the energy-density matrix :math:`E`) on the sparse pattern
    from the occupied states. Its parts scale differently with the number of orbitals :math:`N`: the Bloch sums
    (densification of the sparse :math:`H` and :math:`S`) and the fold of :math:`D` back to the pattern are
    :math:`O(N^2)` in memory and time per k-point, the eigen-decomposition and the products
    :math:`C f C^\dagger` are :math:`O(N^3)` in time and :math:`O(N^2)` in memory. The benchmark measures each part
    on its own so that the stage and the arrays that limit the size of a system can be named, and compares the
    solvers of ``jax_siesta.scf.eigensolver`` on the same Hamiltonian.

Algorithm:
    One system per process (bulk Si or a water box from ``bench_setup``; generated basis; LDA). The Hamiltonian is
    the SCF seed :math:`H_0 + V[\rho_{\mathrm{NA}}]` of ``jax_siesta.scf.driver`` (``--hamiltonian seed``, at a
    low mesh cutoff since the mesh does not enter the solve) or :math:`H_0 = T + V_{\mathrm{KB}}` alone
    (``--hamiltonian h0``, no mesh). For ``nspin`` 2 the down channel is shifted by ``0.005 S`` so that the
    channels differ. Stages, each timed on its first call (with compilation) and then ``--repeat`` more times
    (median and spread), with the peak resident memory above the memory before the stage (``VmHWM`` reset per
    stage, as in ``bench_setup.StageRecorder``):

    - ``overlap_transform``: the transform :math:`X` of :math:`S(\mathbf{k})` (once per SCF);
    - ``assemble_h``: Bloch sums of :math:`H(\mathbf{k})` alone;
    - ``eigh``: :math:`\mathrm{eigh}(X^\dagger H X)`, :math:`C = X U` alone (dense matrices given);
    - ``fermi``: Fermi level and occupations from the eigenvalues;
    - ``states``: the first pass of the SCF solve (assembly, eigen-decomposition and occupations together) with
      the solver of ``--solver``: ``full`` is the driver's compiled pass, ``partial`` the host LAPACK subset solver
      of ``jax_siesta.scf.subset_solver`` with its guard (preceded by ``overlap_factors``, its overlap
      factorisation);
    - ``dm`` and ``edm``: the driver's compiled second pass with the bands the driver keeps.

    The arrays ``D``, ``E`` and the eigenvalues are summarised by checksums, so solvers and code versions can be
    compared (``--npz`` writes them).

    Usage::

        python -m jax_siesta.testing.bench_solve --system si --n 64 --basis DZP --json si64.json
        python -m jax_siesta.testing.bench_solve --system si --n 8 --basis DZP --k-grid 3 3 3 --nspin 2
        python -m jax_siesta.testing.bench_solve --fit si8.json si64.json si216.json   # table and exponents

Invariants:
    - The same system, Hamiltonian and k-mesh for every solver and code version.
    - Timings are wall-clock seconds; the JSON records the machine, the thread variables and the load average.

SIESTA Mapping:
    None (development tool; the SIESTA counterparts of the stages are ``diagon``/``rdiag``/``cdiag`` with their
    LAPACK drivers, ``fermid`` and the density-matrix part of ``diagk``/``diagg``).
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
from typing import Any, Callable

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from jax_siesta.testing.bench_setup import (  # noqa: E402
    PSEUDO_DIR,
    _reset_peak,
    _status_kib,
    silicon,
    water_box,
)


def _timed_stage(name: str, fn: Callable[[], Any], repeat: int, log: dict[str, Any]) -> Any:
    """Run ``fn`` once (compilation included) and ``repeat`` more times; record times and the peak increment."""
    rows = []
    out = None
    for i in range(1 + max(int(repeat), 0)):
        rss0 = _status_kib("VmRSS")
        _reset_peak()
        t0 = time.perf_counter()
        out = jax.block_until_ready(fn())
        dt = time.perf_counter() - t0
        hwm = _status_kib("VmHWM")
        rows.append({"time_s": dt, "peak_increment_mib": (hwm - rss0) / 1024.0, "peak_mib": hwm / 1024.0})
        if i == 0:
            print(f"[bench_solve] {name:<18s} first {dt:9.3f} s  peak +{(hwm - rss0) / 1024.0:8.1f} MiB "
                  f"({hwm / 1024.0:8.1f})", file=sys.stderr, flush=True)  # fmt: skip
    steady = rows[1:] or rows
    times = [r["time_s"] for r in steady]
    log[name] = {
        "first_time_s": rows[0]["time_s"],
        "first_peak_increment_mib": rows[0]["peak_increment_mib"],
        "time_s": float(np.median(times)),
        "time_min_s": float(np.min(times)),
        "time_max_s": float(np.max(times)),
        "peak_increment_mib": float(max(r["peak_increment_mib"] for r in steady)),
        "peak_mib": float(max(r["peak_mib"] for r in rows)),
    }
    if len(rows) > 1:
        print(f"[bench_solve] {name:<18s} steady {log[name]['time_s']:9.3f} s (min {log[name]['time_min_s']:.3f}, "
              f"max {log[name]['time_max_s']:.3f})  peak +{log[name]['peak_increment_mib']:8.1f} MiB",
              file=sys.stderr, flush=True)  # fmt: skip
    return out


def _checksum(x: Any) -> dict[str, float]:
    a = np.asarray(x)
    return {"sum": float(np.sum(np.real(a))), "sum_abs": float(np.sum(np.abs(a))), "l2": float(np.linalg.norm(a))}


def run_benchmark(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run the solve stages for one system and collect timings, memory, sizes and checksums.

    Theory:
        See the module docstring.

    Algorithm:
        Builds system, basis, pattern, two-centre matrices and the Hamiltonian, then times the stages with
        ``_timed_stage``; the driver's compiled functions are those of a run with ``--solver``.

    Parameters:
        args: Parsed command-line options (see ``main``).

    Returns:
        ``(summary, arrays)``: the JSON-serialisable summary and the arrays of D, E and the eigenvalues.

    Invariants:
        The arrays depend only on the system, the basis, the k-mesh, the solver and the code version.

    SIESTA Mapping:
        None.
    """
    from jax_siesta.app.basis import build_species
    from jax_siesta.core.types import KB_HARTREE_PER_KELVIN, SCFConfig
    from jax_siesta.grid.mesh import _pack_basis_grid_buffers, _pack_na_buffers, choose_mesh_dimensions
    from jax_siesta.integrals.two_center import TwoCenterEvaluator
    import jax_siesta.scf.driver as drv
    import jax_siesta.scf.eigensolver as es
    from jax_siesta.scf.occupations import fermi_level, occupation_kind, signed_occupations
    from jax_siesta.species.psml import PSMLBasisLoader, build_sparse_pattern
    import jax.numpy as jnp

    load_start = list(os.getloadavg())
    if args.system == "si":
        structure = silicon(args.n)
        labels = ["Si"]
    elif args.system == "water":
        structure = water_box(args.n)
        labels = ["O", "H"]
    else:
        raise ValueError(args.system)
    temp_ha = float(args.temperature_k) * KB_HARTREE_PER_KELVIN
    config = SCFConfig(nspin=args.nspin, xc_functional="LDA", mesh_cutoff_ry=float(args.mesh_cutoff),
                       electronic_temp_ha=temp_ha, occupation_function=args.occupation,
                       mp_order=int(args.mp_order))  # fmt: skip
    t0 = time.perf_counter()
    sp = {lab: build_species(lab, PSEUDO_DIR / f"{lab}.psml", basis=args.basis, xc="LDA")[0] for lab in labels}
    basis = PSMLBasisLoader().build_basis(structure, sp, include_soc_projectors=False)
    pattern = build_sparse_pattern(structure, basis)
    two_center = TwoCenterEvaluator().evaluate(structure, basis, pattern, config)
    jax.block_until_ready(two_center.overlap)
    h0 = drv.build_h0_sparse(two_center, 1)
    if args.hamiltonian == "seed":
        mesh_shape = choose_mesh_dimensions(structure.cell, config.mesh_cutoff_ry, criterion=config.mesh_criterion)
        packed = _pack_basis_grid_buffers(basis, pattern)
        na_packed = _pack_na_buffers(structure, basis)
        h1 = drv._seed_grids_and_hamiltonian(
            structure.positions, structure.cell, packed, na_packed, h0,
            mesh_shape=tuple(int(x) for x in mesh_shape), nspin=1, seed_functional="LDA", with_tau_core=False,
            n_edges=pattern.n_edges, sym=None,
        )[0]  # fmt: skip
        h1 = jax.block_until_ready(h1)
        del packed, na_packed
    else:
        mesh_shape = (0, 0, 0)
        h1 = h0
    h_mat = h1 if args.nspin == 1 else jnp.concatenate([h1, h1 + 0.005 * two_center.overlap[None]], axis=0)
    setup_s = time.perf_counter() - t0
    rss_setup = _status_kib("VmRSS") / 1024.0
    print(f"[bench_solve] set-up {setup_s:.1f} s, RSS {rss_setup:.0f} MiB, N = {pattern.n_orb}, "
          f"edges = {pattern.n_edges}", file=sys.stderr, flush=True)  # fmt: skip

    kmesh = drv.build_monkhorst_pack_mesh(tuple(args.k_grid), (0.0, 0.0, 0.0), time_reversal=args.time_reversal)
    n_electrons = float(basis.total_valence_electrons)
    occupation = occupation_kind(config.occupation_function, config.mp_order)
    signed = signed_occupations(*occupation)
    plan, real_k = es.bloch_assembly_plan(pattern, kmesh, args.nspin)
    n_basis = pattern.n_orb
    n_ch = 2 if args.nspin == 2 else 1
    k_batch = es.choose_k_batch_size(kmesh.n_k, pattern.n_edges, n_basis, n_ch)
    chunk, n_chunks = es._chunk_count(kmesh.n_k, k_batch)
    stages: dict[str, Any] = {}

    x_k = _timed_stage("overlap_transform", lambda: drv._overlap_transform_compiled(
        two_center.overlap, pattern, kmesh, plan, nspin=args.nspin, real_k=real_k, k_batch=k_batch)[0],
        args.repeat, stages)  # fmt: skip

    @jax.jit
    def _assemble(h: jax.Array, kp: jax.Array, pl: Any) -> jax.Array:
        ph = es._bloch_phases(kp, pattern, real_k, pl)
        return es._chunk_hamiltonians(h, ph, pattern, args.nspin, real_k, pl)

    kp0 = es._chunked(kmesh.kpoints_frac, chunk)[0]
    h_k: jax.Array | None = _timed_stage("assemble_h", lambda: _assemble(h_mat, kp0, plan), args.repeat, stages)

    @jax.jit
    def _eigh(hk: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.vmap(jax.vmap(es._solve_with_transform_single), in_axes=(0, None))(hk, x)

    x0: jax.Array | None = es._chunked(x_k, chunk)[0]
    ev0, _ = _timed_stage("eigh", lambda: _eigh(h_k, x0), args.repeat, stages)
    h_k = x0 = None  # release the dense matrices before the next stages

    w0 = es._chunked(kmesh.weights, chunk, zero_pad=True)[0]

    @jax.jit
    def _fermi(ev: jax.Array, w: jax.Array) -> jax.Array:
        flat = jnp.moveaxis(ev, 0, 1).reshape(ev.shape[1], -1)
        return fermi_level(flat, w, n_electrons, temp_ha, 2.0 if args.nspin == 1 else 1.0, *occupation)[0]

    _timed_stage("fermi", lambda: _fermi(ev0, w0), args.repeat, stages)

    x_k = None
    n_states_used = n_basis
    if args.solver == "full":
        x_k = drv._overlap_transform_compiled(two_center.overlap, pattern, kmesh, plan, nspin=args.nspin,
                                              real_k=real_k, k_batch=k_batch)[0]  # fmt: skip
        states = _timed_stage("states", lambda: drv._states_compiled(
            h_mat, jnp.asarray(temp_ha), x_k, pattern, kmesh, plan, jnp.asarray(n_electrons), nspin=args.nspin,
            real_k=real_k, k_batch=k_batch, occupation=occupation), args.repeat, stages)  # fmt: skip
        del x_k
    else:
        from jax_siesta.scf import subset_solver as ss

        choice = ss.choose_eigensolver("partial", args.eigenstates, n_electrons, args.nspin, n_basis,
                                       lapack_driver=args.lapack_driver)  # fmt: skip
        factors = _timed_stage("overlap_factors", lambda: ss.host_overlap_factors(
            two_center.overlap, pattern, kmesh, args.nspin, plan, real_k, k_batch), args.repeat, stages)  # fmt: skip
        w_c = es._chunked(kmesh.weights, chunk, zero_pad=True)
        count = [choice.n_states]

        def _partial() -> Any:
            while True:
                st = ss.host_eigen_states(h_mat, factors, pattern, kmesh, n_electrons, temp_ha, args.nspin, plan,
                                          k_batch, count[0], occupation, lapack_driver=args.lapack_driver)  # fmt: skip
                if count[0] >= n_basis or ss.states_cover_occupations(st, temp_ha, occupation, w_c)[0]:
                    return st
                count[0] = ss.grown_states(count[0], n_basis)

        states = _timed_stage("states", _partial, args.repeat, stages)
        n_states_used = count[0]
    n_keep_default = es.default_n_keep(n_electrons, args.nspin, n_basis)
    n_keep = drv._bands_to_keep(states.band_max_occ, min(n_keep_default, int(states.evals.shape[-1])))
    n_keep_arg = n_keep if n_keep < n_basis else None
    dm = _timed_stage("dm", lambda: drv._density_from_states_compiled(
        states, pattern, kmesh, plan, nspin=args.nspin, real_k=real_k, n_keep=n_keep_arg, with_edm=False,
        signed=signed), args.repeat, stages)  # fmt: skip
    edm = _timed_stage("edm", lambda: drv._density_from_states_compiled(
        states, pattern, kmesh, plan, nspin=args.nspin, real_k=real_k, n_keep=n_keep_arg, with_edm=True,
        signed=signed), args.repeat, stages)  # fmt: skip

    arrays = {"dm": np.asarray(dm), "edm": np.asarray(edm), "evals": np.asarray(states.evals),
              "fermi_ha": np.asarray(states.fermi_ha), "e_band_ha": np.asarray(states.e_band_ha)}  # fmt: skip
    n_bands_computed = int(states.evals.shape[-1])
    summary = {
        "system": args.system, "n": int(args.n), "basis": args.basis, "nspin": int(args.nspin),
        "k_grid": list(args.k_grid), "time_reversal": bool(args.time_reversal), "hamiltonian": args.hamiltonian,
        "solver": args.solver, "eigenstates": args.eigenstates, "lapack_driver": args.lapack_driver,
        "occupation": list(occupation), "temperature_k": float(args.temperature_k),
        "sizes": {"n_atoms": int(structure.n_atoms), "n_orbitals": int(pattern.n_orb), "n_edges": int(pattern.n_edges),
                  "n_k": int(kmesh.n_k), "k_batch": int(k_batch), "n_chunks": int(n_chunks), "real_k": bool(real_k),
                  "cell_plan": bool(plan is not None and len(plan) == 4), "mesh_shape": [int(x) for x in mesh_shape],
                  "n_electrons": n_electrons, "n_keep": int(n_keep), "n_bands_computed": n_bands_computed,
                  "n_states_used": int(n_states_used)},
        "stages": stages,
        "setup_s": setup_s, "rss_setup_mib": rss_setup,
        "peak_rss_mib": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0,
        "load_average": {"start": load_start, "end": list(os.getloadavg())},
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count(), "device": str(jax.devices()[0]),
                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                    "XLA_FLAGS": os.environ.get("XLA_FLAGS"), "JSIESTA_K_BATCH": os.environ.get("JSIESTA_K_BATCH")},
        "results": {"fermi_ha": float(arrays["fermi_ha"]), "e_band_ha": float(arrays["e_band_ha"]),
                    "checksum_dm": _checksum(arrays["dm"]), "checksum_edm": _checksum(arrays["edm"]),
                    "evals_lowest": np.asarray(arrays["evals"]).reshape(-1)[:4].tolist()},
    }  # fmt: skip
    return summary, arrays


def fit_exponents(paths: list[str]) -> dict[str, Any]:
    r"""Table of stage times and peak increments against the number of orbitals, with fitted exponents.

    Theory:
        For a cost :math:`c N^p` the exponent is the slope of :math:`\log c` against :math:`\log N` (:math:`N` the
        number of orbitals); a least-squares fit over the sizes gives :math:`p` per stage.

    Algorithm:
        Groups the summaries by (nspin, k-grid, solver, Hamiltonian), sorts by orbital count, fits the steady
        times and the peak increments (values below 1 ms or 1 MiB left out).

    Parameters:
        paths: JSON files written by this module.

    Returns:
        A dict per group with ``n_orbitals`` and, per stage, times, peaks and exponents.

    Invariants:
        Exponents are ``None`` with fewer than two usable sizes.

    SIESTA Mapping:
        None.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for p in paths:
        s = json.loads(Path(p).read_text())
        key = f"nspin{s['nspin']}/k{'x'.join(map(str, s['k_grid']))}/{s['solver']}/{s['hamiltonian']}"
        groups.setdefault(key, []).append(s)
    out: dict[str, Any] = {}
    for key, runs in groups.items():
        runs.sort(key=lambda s: s["sizes"]["n_orbitals"])
        n = np.array([s["sizes"]["n_orbitals"] for s in runs], dtype=np.float64)
        stages: dict[str, Any] = {}
        for name in runs[-1]["stages"]:
            t = np.array([s["stages"].get(name, {}).get("time_s", np.nan) for s in runs], dtype=np.float64)
            m = np.array([s["stages"].get(name, {}).get("peak_increment_mib", np.nan) for s in runs], dtype=np.float64)

            def _fit(y: np.ndarray, floor: float) -> float | None:
                ok = np.isfinite(y) & (y > floor)
                if np.count_nonzero(ok) < 2:
                    return None
                return float(np.polyfit(np.log(n[ok]), np.log(y[ok]), 1)[0])

            stages[name] = {"time_s": t.tolist(), "peak_increment_mib": m.tolist(),
                            "time_exponent": _fit(t, 1e-3), "memory_exponent": _fit(m, 1.0)}  # fmt: skip
        out[key] = {"n_orbitals": n.astype(int).tolist(), "labels": [f"{s['system']}{s['n']} {s['basis']}" for s in runs],
                    "peak_rss_mib": [s["peak_rss_mib"] for s in runs], "stages": stages}  # fmt: skip
    return out


def _print_fit(fit: dict[str, Any]) -> None:
    """Plain-text table of ``fit_exponents``."""
    for key, g in fit.items():
        print(f"== {key}: {g['labels']} N = {g['n_orbitals']}, process peak MiB = "
              f"{[round(x) for x in g['peak_rss_mib']]}")  # fmt: skip
        for name, s in g["stages"].items():
            ts = " ".join(f"{x:8.3f}" for x in s["time_s"])
            ms = " ".join(f"{x:8.0f}" for x in s["peak_increment_mib"])
            te, me = s["time_exponent"], s["memory_exponent"]
            print(f"  {name:<18s} t[s] {ts} | p={te if te is None else round(te, 2)}   "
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
    p.add_argument("--system", choices=("si", "water"), default="si")
    p.add_argument("--n", type=int, default=8, help="atoms (si: 8 k^3) or molecules (water: m^3)")
    p.add_argument("--basis", default="SZ")
    p.add_argument("--nspin", type=int, choices=(1, 2), default=1)
    p.add_argument("--k-grid", nargs=3, type=int, default=[1, 1, 1])
    p.add_argument("--time-reversal", action="store_true", help="fold k / -k pairs")
    p.add_argument("--hamiltonian", choices=("seed", "h0"), default="seed")
    p.add_argument("--mesh-cutoff", type=float, default=50.0, help="Ry, for the seed Hamiltonian only")
    p.add_argument("--temperature-k", type=float, default=300.0)
    p.add_argument("--occupation", default="fd")
    p.add_argument("--mp-order", type=int, default=1)
    p.add_argument("--solver", choices=("full", "partial"), default="full", help="solver of the SCF")
    p.add_argument("--eigenstates", type=int, default=None,
                   help="states of the partial solver (NumberOfEigenStates: > 0 count, < 0 above the occupied ones)")
    p.add_argument("--lapack-driver", choices=("evr", "evx"), default="evr")
    p.add_argument("--repeat", type=int, default=2, help="calls after the first one, per stage")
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
