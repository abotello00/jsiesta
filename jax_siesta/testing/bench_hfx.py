#!/usr/bin/env python3
r"""Benchmark of the exact exchange of hybrid functionals: time and memory per stage against system size.

Theory:
    The exact-exchange matrix :math:`K_{\mu\lambda} = \sum_{\nu\sigma} P_{\nu\sigma}(\mu\nu|\lambda\sigma)_w` is the
    expensive term of a hybrid calculation. Its cost has a set-up part (fits or auxiliary functions, shell pairs,
    integrals that do not depend on the density matrix) paid once per geometry and a part paid in every SCF
    iteration (the contraction with the density matrix). Two routes are measured: the four-centre route
    (``Nao2GtoExchange``: Gaussian fits, screened four-centre integrals recomputed in each build) and the local
    resolution of the identity (``LocalRIExchange``: auxiliary functions on the atoms of each orbital pair,
    three-centre coefficients and two-centre Coulomb matrices computed once, a tensor contraction per build). The
    error of the second route against the first, which is the reference inside jsiesta, is recorded for the
    exchange energy and the exchange matrix at the same density matrix.

Algorithm:
    One system per process. A semilocal (PBE) self-consistent run at a loose tolerance gives a realistic density
    matrix (density screening depends on it); it is cached in an ``.npz`` file keyed by the system so that the
    exchange routes can be timed in separate processes. Then, for each route: set-up, one full build (or several,
    the minimum is kept), and optionally the gradient (forces and strain derivative) of the four-centre route.
    Each stage records wall time and peak resident memory with ``bench_setup.StageRecorder``.

    Systems: ``water`` (``n`` molecules, cluster with 4 Angstrom of vacuum, ``n`` in 1, 2, 4, 8, ...: the
    molecules of a cubic lattice at 1 g/cm^3 taken in order), ``si`` (diamond Si, ``n`` = 2 primitive cell
    or 8 k^3 atoms), with a k-point grid ``--k``.

    Usage::

        python -m jax_siesta.testing.bench_hfx --system water --n 2 --basis DZP --xc HSE06 --json w2.json
        python -m jax_siesta.testing.bench_hfx --system si --n 2 --k 3 --basis SZ --routes four_centre ri
        python -m jax_siesta.testing.bench_hfx --fit w1.json w2.json w4.json   # table and exponents

Invariants:
    - The same system, basis and density matrix for every route, so the errors are those of the route alone.
    - Timings are wall-clock seconds on the machine recorded in the JSON; they vary by tens of percent with load.

SIESTA Mapping:
    None (development tool; HONPAS ``setup_hfx`` is the four-centre build).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from jax_siesta.testing.bench_setup import PSEUDO_DIR, StageRecorder, _status_kib, silicon  # noqa: E402

ANG = 1.0 / 0.529177210903
HARTREE_EV = 27.211386245988


def water_cluster(n_molecules: int, seed: int = 7) -> Any:
    r"""Isolated cluster of the first ``n_molecules`` water molecules of a lattice at 1 g/cm^3.

    Theory:
        Hydrogen-bond distances (O-O 3.1 Angstrom), random orientations; an isolated system in a box with 4 Angstrom
        of vacuum on each side (no orbital overlaps an image).

    Algorithm:
        Molecules on a cubic lattice of spacing 3.104 Angstrom filled in the order x, y, z of a cube of side
        :math:`\lceil n^{1/3} \rceil`, rotated by random rotations (QR of a Gaussian matrix, fixed seed).

    Parameters:
        n_molecules: Number of molecules.
        seed: Seed of the orientations.

    Returns:
        ``Structure`` with species ``O`` and ``H`` and ``pbc`` false.

    Invariants:
        Deterministic for a given seed; the first molecules do not depend on ``n_molecules``.

    SIESTA Mapping:
        None.
    """
    from jax_siesta.app.calculation import make_structure

    m = max(1, math.ceil(n_molecules ** (1.0 / 3.0) - 1e-9))
    spacing, r_oh, ang = 3.104, 0.9572, math.radians(104.52)
    local = np.array([[0.0, 0.0, 0.0], [r_oh * math.sin(ang / 2), 0.0, r_oh * math.cos(ang / 2)],
                      [-r_oh * math.sin(ang / 2), 0.0, r_oh * math.cos(ang / 2)]])  # fmt: skip
    rng = np.random.default_rng(seed)
    symbols: list[str] = []
    pos: list[np.ndarray] = []
    count = 0
    for k in range(m):
        for j in range(m):
            for i in range(m):
                if count == n_molecules:
                    break
                q, r = np.linalg.qr(rng.normal(size=(3, 3)))
                q = q * np.sign(np.diag(r))
                centre = np.array([i, j, k], dtype=float) * spacing
                for s, x in zip(("O", "H", "H"), local, strict=True):
                    symbols.append(s)
                    pos.append(centre + q @ x)
                count += 1
    xyz = np.array(pos)
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    cell = np.diag(hi - lo + 8.0)
    return make_structure(cell, symbols, xyz - lo + 4.0, units="Ang", pbc=(False, False, False))


def silicon_cell(n_atoms: int) -> Any:
    r"""Diamond Si: the primitive two-atom cell (``n_atoms = 2``) or ``8 k^3`` atoms in conventional cells.

    Theory:
        a = 10.26 Bohr; one atom displaced slightly so that no force vanishes by symmetry.

    Algorithm:
        ``bench_setup.silicon`` for ``8 k^3``; the fcc primitive cell for two atoms.

    Parameters:
        n_atoms: 2 or ``8 k^3``.

    Returns:
        ``Structure``.

    Invariants:
        Deterministic.

    SIESTA Mapping:
        None.
    """
    from jax_siesta.app.calculation import make_structure

    if n_atoms != 2:
        return silicon(n_atoms)
    a = 10.26
    cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    frac = np.array([[0.0, 0.0, 0.0], [0.25 + 0.003, 0.25 - 0.001, 0.25 + 0.002]])
    return make_structure(cell, ["Si", "Si"], frac, fractional=True, units="Bohr")


def _system(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    if args.system == "water":
        return water_cluster(args.n), {"split_norm_h": 0.5}
    if args.system == "si":
        return silicon_cell(args.n), {}
    raise ValueError(args.system)


def _semilocal_density_matrix(args: argparse.Namespace, rec: StageRecorder) -> tuple[Any, np.ndarray, int]:
    """PBE run of the system (cached in ``--dm-cache``); returns the results, the density matrix and ``nspin``."""
    from jax_siesta.app.calculation import Calculation

    structure, extra = _system(args)
    k = (args.k, args.k, args.k) if args.system == "si" else (1, 1, 1)
    calc = Calculation.from_structure(
        structure, pseudo_dir=PSEUDO_DIR, basis=args.basis, k_grid=k, mesh_cutoff_ry=float(args.mesh_cutoff),
        xc_functional="PBE", nspin=int(args.nspin), max_scf_iterations=int(args.scf_iterations),
        d_tol=1e-4, h_tol_ha=1e-4, **extra,
    )  # fmt: skip
    cache = Path(args.dm_cache) if args.dm_cache else None
    if cache is not None and cache.exists():
        saved = np.load(cache)
        res = rec.run("pbe_setup_no_scf", lambda: calc.run(must_converge=False, compute_forces_stress=False,
                                                            initial_dm=saved["dm"]))  # fmt: skip
        return res, np.asarray(saved["dm"]), int(args.nspin)
    res = rec.run("pbe_scf", lambda: calc.run(must_converge=False, compute_forces_stress=False))
    dm = np.asarray(res.scf_state.dm_out)
    if cache is not None:
        np.savez(cache, dm=dm)
    return res, dm, int(args.nspin)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run the stages for one system and collect timings, memory, sizes and the errors between the routes.

    Theory:
        See the module docstring.

    Algorithm:
        PBE density matrix, then each route of ``--routes`` through a ``StageRecorder``.

    Parameters:
        args: Parsed command-line options (see ``main``).

    Returns:
        JSON-serialisable summary.

    Invariants:
        Errors are reported against the four-centre route when both ran.

    SIESTA Mapping:
        None.
    """
    from jax_siesta.xc.functional import exact_exchange_spec

    rec = StageRecorder()
    res, dm, nspin = _semilocal_density_matrix(args, rec)
    structure, basis, pattern = res.structure, res.basis, res.pattern
    spec = exact_exchange_spec(args.xc)
    summary: dict[str, Any] = {
        "system": args.system, "n": args.n, "k": args.k, "basis": args.basis, "xc": args.xc, "nspin": nspin,
        "n_atoms": int(structure.n_atoms), "n_orb": int(basis.n_orb), "n_edges": int(pattern.n_edges),
        "machine": platform.machine(),"cpu_count": os.cpu_count(), "threads": os.environ.get("OMP_NUM_THREADS"),
        "load_start": list(os.getloadavg()),
    }  # fmt: skip
    results: dict[str, tuple[np.ndarray, float]] = {}
    stage: Any = None
    for route in args.routes:
        if route == "four_centre":
            from jax_siesta.hfx import Nao2GtoExchange

            stage = rec.run(f"{route}_setup", lambda: Nao2GtoExchange(
                structure, basis, pattern, spec, n_gauss=args.n_gauss, screen_tol=args.screen_tol))  # fmt: skip
        elif route == "ri":
            from jax_siesta.hfx.local_ri import LocalRIExchange

            stage = rec.run(f"{route}_setup", lambda: LocalRIExchange(
                structure, basis, pattern, spec, n_gauss=args.n_gauss, threshold=args.ri_threshold,
                extra_threshold=args.ri_extra_threshold))  # fmt: skip
            summary["ri_sizes"] = dict(stage.sizes)
        else:
            raise ValueError(route)
        times = []
        out: tuple[np.ndarray, float] = (np.zeros(0), 0.0)
        for rep in range(max(1, args.repeat)):
            t0 = time.perf_counter()
            out = rec.run(f"{route}_build" + ("" if rep == 0 else f"_{rep}"), lambda: stage.matrix_and_energy(dm, nspin))  # noqa: B023
            times.append(time.perf_counter() - t0)
        summary[f"{route}_build_min_s"] = min(times)
        summary[f"{route}_stats"] = dict(getattr(stage, "last_stats", {}))
        summary[f"{route}_e_x_ev"] = float(out[1]) * HARTREE_EV
        results[route] = (np.asarray(out[0]), float(out[1]))
        if args.gradient and route == "four_centre":
            rec.run(f"{route}_gradient", lambda: stage.forces_and_strain_derivative(dm, nspin))  # noqa: B023
        stage = None
    if "four_centre" in results and "ri" in results:
        h4, e4 = results["four_centre"]
        hr, er = results["ri"]
        summary["ri_error_e_x_mev_per_atom"] = (er - e4) * HARTREE_EV * 1e3 / int(structure.n_atoms)
        summary["ri_error_h_x_max_mev"] = float(np.max(np.abs(hr - h4))) * HARTREE_EV * 1e3
    summary["stages"] = rec.stages
    summary["rss_end_mib"] = _status_kib("VmRSS") / 1024.0
    return summary


def fit_exponents(paths: list[str]) -> dict[str, Any]:
    """Table of the stage times against the number of atoms and the fitted exponents :math:`t \\propto N^p`.

    Theory:
        A straight line in :math:`\\log t` against :math:`\\log N` over the largest systems gives the exponent.

    Algorithm:
        Least squares over all summaries given, per stage.

    Parameters:
        paths: JSON summaries written by ``--json``.

    Returns:
        ``{"rows": [...], "exponents": {stage: p}}``.

    Invariants:
        Stages missing in a summary are left out of that stage's fit.

    SIESTA Mapping:
        None.
    """
    rows = [json.loads(Path(p).read_text()) for p in paths]
    rows.sort(key=lambda r: r["n_atoms"])
    stages = sorted({s for r in rows for s in r["stages"]})
    exps: dict[str, float] = {}
    for s in stages:
        pts = [(r["n_atoms"], r["stages"][s]["time_s"]) for r in rows if s in r["stages"] and r["stages"][s]["time_s"] > 0]
        if len(pts) >= 2:
            x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
            exps[s] = float(np.polyfit(x, y, 1)[0])
    return {"rows": rows, "exponents": exps}


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Theory:
        See the module docstring.

    Algorithm:
        Parses options; either fits saved summaries or runs one system and prints (and optionally writes) its
        summary.

    Parameters:
        argv: Arguments (default ``sys.argv[1:]``).

    Returns:
        Exit status.

    Invariants:
        Writes nothing into the repository unless a path there is given.

    SIESTA Mapping:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--system", choices=("water", "si"), default="water")
    p.add_argument("--n", type=int, default=1, help="water molecules, or Si atoms (2 or 8 k^3)")
    p.add_argument("--k", type=int, default=1, help="k-point divisions per direction (si)")
    p.add_argument("--basis", default="DZP")
    p.add_argument("--xc", default="HSE06")
    p.add_argument("--nspin", type=int, default=1)
    p.add_argument("--mesh-cutoff", type=float, default=100.0, help="Ry")
    p.add_argument("--scf-iterations", type=int, default=30)
    p.add_argument("--n-gauss", type=int, default=5)
    p.add_argument("--screen-tol", type=float, default=1e-7)
    p.add_argument("--ri-threshold", type=float, default=1e-4)
    p.add_argument("--ri-extra-threshold", type=float, default=1e-2)
    p.add_argument("--routes", nargs="+", default=["four_centre"], choices=("four_centre", "ri"))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--gradient", action="store_true")
    p.add_argument("--dm-cache", default=None, help=".npz file for the PBE density matrix")
    p.add_argument("--json", default=None)
    p.add_argument("--fit", nargs="+", default=None)
    args = p.parse_args(argv)
    if args.fit:
        fit = fit_exponents(args.fit)
        for r in fit["rows"]:
            cols = "  ".join(f"{s}={v['time_s']:.2f}s/{v['peak_mib']:.0f}MiB" for s, v in r["stages"].items())
            print(f"{r['system']}{r['n']} atoms={r['n_atoms']} orb={r['n_orb']}  {cols}")
        print("exponents:", json.dumps(fit["exponents"], indent=1))
        return 0
    summary = run_benchmark(args)
    text = json.dumps(summary, indent=1, default=float)
    print(text)
    if args.json:
        Path(args.json).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
