"""Kohn-Sham step of a charge self-consistent cycle with a many-body solver of the down-folded model.

    python csc_dft_step.py INPUT.fdf [--interaction] [--mix 0.7] [--workdir DIR]

The target bands and the trial orbitals are those of ``Downfold.Bands`` and ``%block Downfold.Orbitals`` of the
input file (or ``--bands`` and ``--orbital`` on the command line, counted from one).

Each call does one Kohn-Sham calculation and writes what the solver needs:

* first call (no ``csc_state.pkl`` in the working directory): the ordinary calculation; with ``--interaction`` also
  the constrained-RPA interaction, written once to ``LABEL.downfold.h5`` (it is kept fixed during the cycle);
* later calls: the occupation change ``LABEL.dmft_out.h5`` of the solver is turned into a correction of the density
  matrix with the states of the previous call, the Kohn-Sham potential is converged for the corrected density, and
  the new model is written.

Files written at every call: ``LABEL.subspace.h5`` (model Hamiltonian and Kohn-Sham occupations on the k-mesh, for
``triqs_dmft_step.py``), ``csc_state.pkl`` (states of this call) and one line in ``csc_history.dat``.
"""

import argparse
import pickle
import time
from pathlib import Path

import numpy as np

import jax_siesta as js
from jax_siesta.core.types import HARTREE_TO_EV
from jax_siesta.downfold import correlated_subspace, read_occupation_change

p = argparse.ArgumentParser()
p.add_argument("fdf")
p.add_argument("--pseudo-dir", default=None)
p.add_argument("--bands", type=int, nargs=2, default=None, help="first and last target band, from one")
p.add_argument("--orbital", type=int, nargs="+", action="append", default=None, help="atom l m [zeta], atom from one")
p.add_argument("--interaction", action="store_true", help="first call: compute the cRPA interaction")
p.add_argument("--cutoff-ha", type=float, default=5.0)
p.add_argument("--mix", type=float, default=1.0, help="fraction of the new density correction")
p.add_argument("--workdir", default=".")
a = p.parse_args()

work = Path(a.workdir)
work.mkdir(parents=True, exist_ok=True)
calc = js.Calculation.from_fdf(a.fdf, pseudo_dir=a.pseudo_dir)
label = calc.label
from_input = dict(calc.info.get("downfold") or {})
orbitals = [(o[0] - 1, *o[1:]) for o in a.orbital] if a.orbital else from_input.get("orbitals")
bands = tuple(range(a.bands[0] - 1, a.bands[1])) if a.bands else from_input.get("bands")
if not orbitals or not bands:
    raise SystemExit("csc: target bands and trial orbitals are needed (Downfold.Bands and Downfold.Orbitals, or --bands and --orbital)")
state_path = work / "csc_state.pkl"
t0 = time.time()

correction, previous, iteration, change = None, None, 0, float("nan")
if state_path.exists():
    with open(state_path, "rb") as fh:
        previous = pickle.load(fh)  # noqa: S301 - written by this script
    iteration = previous["iteration"] + 1
    delta = read_occupation_change(work / f"{label}.dmft_out.h5")
    correction = previous["subspace"].density_matrix_correction(delta)
    if previous["correction"] is not None:
        change = float(np.abs(correction - previous["correction"]).max())
        correction = a.mix * correction + (1.0 - a.mix) * previous["correction"]
    else:
        change = float(np.abs(correction).max())
        correction = a.mix * correction

results = calc.run(
    log=print, dm_correction=correction, initial_dm=None if previous is None else previous["dm"], must_converge=False,
)
if not results.converged:
    raise SystemExit("csc: the Kohn-Sham cycle did not converge")
subspace = correlated_subspace(results, orbitals, bands)
subspace.write(work / f"{label}.subspace.h5")
if previous is None and a.interaction:
    options = {k: v for k, v in from_input.items() if k not in ("orbitals", "bands", "window_ev", "outer_bands")}
    options.setdefault("cutoff_ha", a.cutoff_ha)
    model = results.downfold(orbitals, bands=bands, log=print, **options)
    print("\n".join(model.summary_lines()))
    model.write_hdf5(work / f"{label}.downfold.h5")
    model.write_hr(work / f"{label}_hr.dat")

h_k = subspace.target.hamiltonian_k() * HARTREE_TO_EV
h_change = float("nan") if previous is None else float(np.abs(h_k - previous["h_k"]).max())
width = np.linalg.eigvalsh(h_k)
with open(state_path, "wb") as fh:
    pickle.dump(
        {"iteration": iteration, "subspace": subspace, "correction": correction, "h_k": h_k,
         "dm": np.asarray(results.scf_state.dm_out)},
        fh,
    )
line = (
    f"{iteration:4d} {results.energy_ev:18.8f} {results.fermi_level_ev:12.6f} {width.max() - width.min():10.5f} "
    f"{change:12.3e} {h_change:12.3e} {results.n_iterations:4d} {time.time() - t0:8.1f}"
)
history = work / "csc_history.dat"
if not history.exists():
    history.write_text("# iter  E_KS[D+dD] (eV)   E_F (eV)  bandwidth (eV)  max|d dD|  max|d h(k)| (eV)  scf  time (s)\n")
with open(history, "a") as fh:
    fh.write(line + "\n")
print("csc:", line)
