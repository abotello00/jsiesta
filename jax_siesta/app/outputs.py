r"""Output files of a run in SIESTA's formats: forces, eigenvalues, bands, restart files and a JSON summary.

Theory:
    SIESTA leaves its results in small text files named after ``SystemLabel``, which post-processing tools read.
    They are ``.FA`` (forces), ``.EIG`` (eigenvalues at the SCF k-points), ``.bands`` (eigenvalues along
    ``BandLines``), ``.DOS`` and ``.PDOS`` (``ProjectedDensityOfStates``), and the restart files ``.XV`` and
    ``.DM``; fields on the mesh (``SaveRho``...) are written as Gaussian cube files instead of SIESTA's binary
    grid files. Writing the same files lets those tools and SIESTA
    itself continue from a jsiesta run.

Algorithm:
    Fortran record layouts reproduced with Python formatting (``iofa``, ``ioeig``, ``bands``); the restart files
    are written by ``jax_siesta.io.write_restart_files``.

Invariants:
    - Units are those of SIESTA (eV, eV/Ang, Bohr^-1 for the band path).
    - The layouts follow SIESTA 5 source; ``.XV`` and ``.DM`` are checked byte for byte against SIESTA-written
      files by the test suite, the text files written here (``.FA``, ``.EIG``, ``.bands``, ``.DOS``, ``.PDOS``)
      have not been compared with a SIESTA run.

SIESTA Mapping:
    ``iofa.f``, ``ioeig.f``, ``bands.F`` (output part), ``pdos.F90``, ``ioxv.F``, ``m_iodm.F90``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from jax_siesta.app.calculation import BandStructure, Results
from jax_siesta.io.siesta_files import write_restart_files


def _wrapped(values: np.ndarray, first: str, pad: str, fmt: str, per_line: int = 10) -> str:
    """Fortran-style record: ``first`` + up to ``per_line`` values, continuation lines indented by ``pad``."""
    chunks = [values[i : i + per_line] for i in range(0, len(values), per_line)] or [values]
    return "\n".join(
        (first if i == 0 else pad) + "".join(fmt.format(v) for v in chunk) for i, chunk in enumerate(chunks)
    )


def write_forces(path: str | Path, results: Results) -> None:
    """Write ``<SystemLabel>.FA``: number of atoms, then index and force (eV/Ang) of each atom.

    Theory:
        Forces at the converged density matrix, the quantity relaxation and phonon tools consume.

    Algorithm:
        SIESTA's formats ``(i6)`` and ``(i6,3f12.6)``.

    Parameters:
        path: File name.
        results: Outcome of a run.

    Invariants:
        One line per atom after the header.

    SIESTA Mapping:
        ``iofa.f``.
    """
    forces = results.forces_ev_ang
    lines = [f"{len(forces):6d}"] + [f"{i + 1:6d}{f[0]:12.6f}{f[1]:12.6f}{f[2]:12.6f}" for i, f in enumerate(forces)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_eigenvalues(path: str | Path, results: Results) -> None:
    """Write ``<SystemLabel>.EIG``: Fermi level and the eigenvalues (eV) at every SCF k-point.

    Theory:
        The spectrum on the SCF mesh, from which densities of states are built.

    Algorithm:
        ``Results.eigenvalues_ev`` in the record layout of ``ioeig``: Fermi level, then ``n_bands nspin n_k``,
        then per k-point its index and the eigenvalues (spin up followed by spin down for collinear spin).

    Parameters:
        path: File name.
        results: Outcome of a run.

    Invariants:
        The k-points are those of ``results.kmesh`` (the irreducible ones when symmetry is on), in that order.

    SIESTA Mapping:
        ``ioeig.f``.
    """
    eig = results.eigenvalues_ev()  # (n_ch, n_k, n_bands)
    n_ch, n_k, n_bands = eig.shape
    nspin = results.config.nspin
    lines = [f"{results.fermi_level_ev:17.9e}", f" {n_bands:10d} {min(nspin, 4)} {n_k:10d}"]
    for ik in range(n_k):
        vals = eig[:, ik, :].reshape(-1)
        lines.append(_wrapped(vals, f"{ik + 1:10d}", " " * 10, " {:17.9e}"))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def band_lines_path(
    rows: list[list[str]], scale: str, lattice_constant_bohr: float, reciprocal_cell: Any
) -> tuple[list[tuple[str, tuple[float, float, float]]], list[int]]:
    """Convert the rows of ``%block BandLines`` into a path for ``Results.band_structure``.

    Theory:
        Each row is ``n k1 k2 k3 [label]``: the end point of a line with ``n`` k-points from the previous point.
        ``BandLinesScale ReciprocalLatticeVectors`` gives the points in units of the reciprocal lattice vectors;
        the default ``pi/a`` gives Cartesian coordinates in units of pi over the lattice constant.

    Algorithm:
        For ``pi/a`` the points are converted to fractional coordinates with the inverse reciprocal cell.

    Parameters:
        rows: Token rows of the block.
        scale: Normalised ``BandLinesScale`` (``"pi/a"`` or ``"reciprocallatticevectors"``).
        lattice_constant_bohr: ``LatticeConstant`` in Bohr.
        reciprocal_cell: ``Structure.reciprocal_cell`` (columns are the reciprocal vectors, 1/Bohr).

    Returns:
        ``(path, points_per_segment)`` as taken by ``Results.band_structure``.

    Invariants:
        Raises ``ValueError`` for another scale.

    SIESTA Mapping:
        The input part of ``bands.F`` (``initbands``).
    """
    if scale not in ("pi/a", "reciprocallatticevectors"):
        raise ValueError(f"BandLinesScale {scale!r} is not supported (pi/a or ReciprocalLatticeVectors).")
    b = np.asarray(reciprocal_cell, dtype=np.float64)
    path: list[tuple[str, tuple[float, float, float]]] = []
    counts: list[int] = []
    for row in rows:
        k = np.array([float(row[1]), float(row[2]), float(row[3])])
        if scale == "pi/a":
            k = np.linalg.solve(b, k * np.pi / lattice_constant_bohr)
        label = row[4] if len(row) > 4 else " "
        if path:
            counts.append(int(row[0]))
        path.append((label, (float(k[0]), float(k[1]), float(k[2]))))
    return path, counts


def write_bands(path: str | Path, bands: BandStructure) -> None:
    """Write a band structure as a SIESTA ``<SystemLabel>.bands`` file.

    Theory:
        Band energies in eV against the path length in Bohr^-1, with the positions and labels of the line ends.

    Algorithm:
        Record layout of ``bands.F``: Fermi level; path range; energy range; ``n_bands n_spin n_k``; per k-point
        the path length and the eigenvalues, ``(f10.6,10f12.4,/,(10x,10f12.4))``; number of lines; one
        ``(f12.6,3x,a)`` record per line end with the label in quotes.

    Parameters:
        path: File name.
        bands: Result of ``Results.band_structure``.

    Invariants:
        Non-collinear and spin-orbit runs are written as one spin channel with twice the number of bands.

    SIESTA Mapping:
        The output part of ``bands.F``; the file read by ``gnubands`` and ``sisl``.
    """
    e = bands.energies_ev
    n_ch, n_k, n_bands = e.shape
    lines = [
        f" {bands.fermi_level_ev:22.14f}",
        f" {0.0:22.14f} {bands.distances[-1]:22.14f}",
        f" {e.min():22.14f} {e.max():22.14f}",
        f" {n_bands:11d} {n_ch:11d} {n_k:11d}",
    ]
    for ik in range(n_k):
        lines.append(_wrapped(e[:, ik, :].reshape(-1), f"{bands.distances[ik]:10.6f}", " " * 10, "{:12.4f}"))
    lines.append(f" {len(bands.ticks):11d}")
    lines += [f"{x:12.6f}   '{lbl}'" for x, lbl in bands.ticks]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def fortran_e(value: float, width: int = 17, digits: int = 9) -> str:
    """A number in Fortran's ``Ew.d`` edit descriptor (``0.ddddE+xx``), right-justified to ``width``.

    Theory:
        Fortran writes ``E`` formats with a mantissa in ``[0.1, 1)``; Python's ``e`` format uses ``[1, 10)``.

    Algorithm:
        Decimal exponent, mantissa rounded to ``digits`` digits (renormalised when rounding reaches one).

    Parameters:
        value: Number.
        width: Field width.
        digits: Digits after the decimal point.

    Returns:
        The formatted field.

    Invariants:
        ``float(fortran_e(x))`` equals ``x`` to ``digits`` significant digits.

    SIESTA Mapping:
        ``e17.9`` of ``pdos.F90``.
    """
    x = float(value)
    if x == 0.0 or not np.isfinite(x):
        body = f"0.{'0' * digits}E+00" if x == 0.0 else str(x)
        return body.rjust(width)
    exp = int(np.floor(np.log10(abs(x)))) + 1
    mant = round(abs(x) / 10.0**exp, digits)
    if mant >= 1.0:
        mant /= 10.0
        exp += 1
    sign = "-" if x < 0 else ""
    return f"{sign}{mant:.{digits}f}E{'+' if exp >= 0 else '-'}{abs(exp):02d}".rjust(width)


def _siesta_dos_columns(values: np.ndarray, nspin: int) -> np.ndarray:
    """jsiesta's DOS/PDOS components ``(n_comp, ...)`` to the columns SIESTA writes.

    ``nspin`` 1: half the total (SIESTA's DOS is per spin); 2: up, down; 4 and 8: ``UU, DD, X, Y`` from
    ``(total, mx, my, mz)``.
    """
    if nspin == 1:
        return 0.5 * values[:1]
    if nspin == 2:
        return values[:2]
    total, mx, my, mz = values[0], values[1], values[2], values[3]
    return np.stack([0.5 * (total + mz), 0.5 * (total - mz), mx, my])


def write_dos(path: str | Path, pdos: Any) -> None:
    """Write ``<SystemLabel>.DOS`` in SIESTA's layout: energy (eV) and DOS columns (states/eV).

    Theory:
        The total DOS of ``Results.pdos`` (or ``Results.dos``). SIESTA's ``nspin`` 1 column is per spin (half of
        jsiesta's ``values``); ``nspin`` 2 has up and down; ``nspin`` 4 and 8 have the four spin components
        ``UU, DD, X, Y`` (X and Y the projections of ``m_x`` and ``m_y``).

    Algorithm:
        One record per energy, formats ``(2f20.5)``, ``(3f20.5)`` or ``(5f20.5)`` of ``pdos.F90``.

    Parameters:
        path: File name.
        pdos: ``ProjectedDensityOfStates`` (``total`` is used) or ``DensityOfStates`` (collinear spin only).

    Invariants:
        Written from the SIESTA 5.4.2 source (``pdos.F90``); not compared with a SIESTA-written file.

    SIESTA Mapping:
        ``pdos.F90`` (``.DOS``).
    """
    values = pdos.total if hasattr(pdos, "components") else pdos.values
    if pdos.nspin in (4, 8) and values.shape[0] != 4:
        raise ValueError("write_dos: the .DOS file of nspin 4 and 8 needs the projected DOS (Results.pdos).")
    cols = _siesta_dos_columns(values, pdos.nspin)
    lines = [
        f"{e:20.5f}" + "".join(f"{c:20.5f}" for c in cols[:, i]) for i, e in enumerate(pdos.energies_ev)
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_pdos(path: str | Path, pdos: Any, results: Results) -> None:
    """Write ``<SystemLabel>.PDOS``: SIESTA's XML layout of the projected density of states.

    Theory:
        One ``<orbital>`` element per basis orbital, with its atom, species, position (Bohr) and quantum numbers
        ``n, l, m, z`` (zeta) and ``P`` (polarisation flag), and its PDOS on the energies of
        ``<energy_values>`` (eV, absolute) in states/eV: per spin for ``nspin`` 1, up and down for ``nspin`` 2,
        ``UU DD X Y`` for ``nspin`` 4 and 8.

    Algorithm:
        The text writes of ``pdos.F90`` reproduced: ``<pdos>``, ``<nspin>``, ``<norbitals>``,
        ``<fermi_energy units="eV">`` (``e17.9``), ``<energy_values units="eV">`` (one ``e17.9`` per line), then
        the orbitals (attributes one per line as ``xml_dump_attribute`` writes them, data ``e17.9``,
        ``2(1x,e17.9)`` or ``4f10.5``).

    Parameters:
        path: File name.
        pdos: ``ProjectedDensityOfStates``.
        results: The run (positions, species, atomic numbers).

    Invariants:
        - Written from the SIESTA 5.4.2 source; not compared with a SIESTA-written file. jsiesta does not record
          which shells are polarisation orbitals, so ``P`` is always ``"false"``.
        - Indices count from one, as in SIESTA.

    SIESTA Mapping:
        ``pdos.F90`` (``.PDOS``), the file read by ``fmpdos`` and ``sisl``.
    """
    st = results.structure
    pos = np.asarray(st.positions, dtype=np.float64)
    cols = _siesta_dos_columns(pdos.values, pdos.nspin)  # (n_col, n_orb, n_E)
    n_col = cols.shape[0]
    lines = ["<pdos>", f"<nspin>{n_col}</nspin>", f"<norbitals>{cols.shape[1]}</norbitals>",
             f'<fermi_energy units="eV">{fortran_e(pdos.fermi_level_ev)}</fermi_energy>',
             '<energy_values units="eV">']
    lines += [fortran_e(e) for e in pdos.energies_ev]
    lines.append("</energy_values>")
    for i in range(cols.shape[1]):
        ia = pdos.orbital_atom[i]
        attrs = (
            ("index", str(i + 1)), ("atom_index", str(ia + 1)), ("species", st.species_labels[st.species_indices[ia]]),
            ("Z", str(int(st.atomic_numbers[ia]))),
            ("position", "".join(f"{x:11.6f}" for x in pos[ia])), ("n", str(pdos.orbital_n[i])),
            ("l", str(pdos.orbital_l[i])), ("m", str(pdos.orbital_m[i])), ("z", str(pdos.orbital_zeta[i])),
            ("P", "false"),
        )
        lines.append("<orbital ")
        lines += [f' {name}="{value.rstrip()}" ' for name, value in attrs]
        lines += [">", "<data>"]
        data = cols[:, i, :]
        if n_col == 1:
            lines += [fortran_e(v) for v in data[0]]
        elif n_col == 2:
            lines += [" " + fortran_e(a) + " " + fortran_e(b) for a, b in data.T]
        else:
            lines += ["".join(f"{v:10.5f}" for v in row) for row in data.T]
        lines += ["</data>", "</orbital>"]
    lines.append("</pdos>")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_analysis_outputs(
    results: Results, directory: str | Path, analysis: dict[str, Any], suffix: str = ""
) -> tuple[dict[str, Path], list[str]]:
    """Write the analysis files an input file asked for: ``.DOS``, ``.PDOS``, ``.pdos.json`` and grid files.

    Theory:
        ``%block ProjectedDensityOfStates`` gives the energy window, SIESTA's broadening and the number of
        points (``PDOS.kgrid.MonkhorstPack`` or ``DOS.kgrid.MonkhorstPack`` the k-grid, else the SCF grid);
        ``SaveRho``, ``SaveDeltaRho``, ``SaveElectrostaticPotential``, ``SaveNeutralAtomPotential`` and
        ``SaveTotalPotential`` ask for fields on the mesh.

    Algorithm:
        ``Results.pdos`` once (its total is the DOS), then ``write_dos``, ``write_pdos`` and the JSON;
        ``Results.grid_functions`` once for all requested fields, each written as Gaussian cube files
        ``<label>.<TAG>.cube`` (``<label>.<TAG>.<component>.cube`` for several spin components).

    Parameters:
        results: Outcome of a run.
        directory: Output directory.
        analysis: The ``"analysis"`` entry of ``parse_fdf``.
        suffix: Appended to the file names (``".unconverged"`` for a run that did not converge).

    Returns:
        ``(written, notes)``: mapping from a short key to the path, and lines for the report that say how each
        request was honoured (cube instead of SIESTA's binary grid files).

    Invariants:
        Nothing is computed for options that were not requested.

    SIESTA Mapping:
        ``projected_DOS`` and the ``Save*`` options of ``dhscf``.
    """
    out = Path(directory)
    label = results.label
    written: dict[str, Path] = {}
    notes: list[str] = []
    spec = analysis.get("pdos")
    if spec:
        shift = results.fermi_level_ev if spec.get("relative_to_fermi") else 0.0
        energies = np.linspace(spec["e1_ev"] + shift, spec["e2_ev"] + shift, int(spec["n_points"]))
        pd = results.pdos(
            k_grid=analysis.get("pdos_k_grid"), k_shift=analysis.get("pdos_k_shift"), energies=energies,
            broadening_ev=float(spec["sigma_ev"]),
        )
        write_dos(out / f"{label}.DOS{suffix}", pd)
        write_pdos(out / f"{label}.PDOS{suffix}", pd, results)
        (out / f"{label}.pdos.json{suffix}").write_text(json.dumps(pd.to_dict()) + "\n", encoding="utf-8")
        written.update({
            "DOS": out / f"{label}.DOS{suffix}", "PDOS": out / f"{label}.PDOS{suffix}",
            "pdos.json": out / f"{label}.pdos.json{suffix}",
        })
        n_k = len(pd.kpoints_frac)
        notes.append(
            f"ProjectedDensityOfStates: {label}.DOS and {label}.PDOS written ({n_k} k-points, sigma "
            f"{pd.broadening_ev:g} eV, {len(energies)} energies; SIESTA's layout, the nspin 1 columns per spin) "
            f"and {label}.pdos.json (both spins, all orbitals)"
        )
    grids = analysis.get("grids") or []
    if grids:
        funcs = results.grid_functions(*[fname for _, fname, _ in grids])
        for flabel, fname, tag in grids:
            paths = funcs[fname].write_cube(out / f"{label}.{tag}.cube{suffix}")
            for pth in paths:
                written[pth.name] = pth
            names = ", ".join(pth.name for pth in paths)
            notes.append(f"{flabel}: written as {names} (cube format; SIESTA's binary .{tag} is not written)")
    return written, notes


def write_outputs(
    results: Results,
    directory: str | Path = ".",
    restart_formats: tuple[str, ...] = ("XV", "DM"),
    band_lines: dict[str, Any] | None = None,
    analysis: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Path]:
    """Write the standard set of output files of a run, named ``<label>.<ext>``.

    Theory:
        The files a SIESTA user expects after a single point: results for post-processing and the state for
        restarts.

    Algorithm:
        ``.FA``, ``.EIG`` and ``.json`` always; ``.XV`` / ``.DM`` / ``.nc`` according to ``restart_formats``;
        ``.bands`` when ``band_lines`` (from ``parse_fdf``) has rows. When the SCF did not converge the forces,
        eigenvalues and bands are written as ``<label>.FA.unconverged``, ``.EIG.unconverged`` and
        ``.bands.unconverged`` (and an older ``<label>.FA``, ``.EIG`` or ``.bands`` is removed, so that no
        normal-looking file holds results that are not self-consistent; a converged run removes older
        ``.unconverged`` files in the same way); the restart files and the ``.json`` (with
        ``"converged": false``) are written as usual. ``.FA`` is not written when the run skipped the forces.
        With ``analysis`` (from ``parse_fdf``) the requested DOS, PDOS and grid files follow
        (``write_analysis_outputs``; with the ``.unconverged`` suffix too).

    Parameters:
        results: Outcome of a run.
        directory: Output directory (created if missing).
        restart_formats: Subset of ``("XV", "DM", "nc")``; ``"nc"`` needs the ``netCDF4`` package.
        band_lines: The ``"band_lines"`` entry of ``parse_fdf``.
        analysis: The ``"analysis"`` entry of ``parse_fdf`` (PDOS block, grid files).
        notes: List that receives one line per analysis file request (how it was honoured).

    Returns:
        Mapping from extension to the path written.

    Invariants:
        - Existing files with the same names are overwritten, as SIESTA does.
        - A file named ``<label>.FA`` is only ever written for a converged run.

    SIESTA Mapping:
        ``siesta_analysis`` and ``write_subs`` (``siesta_write_forces``), ``ioeig``, ``bands``, ``iodm``, ``ioxv``.
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    label = results.label
    written: dict[str, Path] = {}
    suffix = "" if results.converged else ".unconverged"

    def target(ext: str) -> Path:
        # remove the other variant left by an earlier run, so that only the files of this run are there
        (out / (f"{label}.{ext}" if suffix else f"{label}.{ext}.unconverged")).unlink(missing_ok=True)
        return out / f"{label}.{ext}{suffix}"

    if results.observables.forces_available:
        write_forces(target("FA"), results)
        written["FA"] = out / f"{label}.FA{suffix}"
    write_eigenvalues(target("EIG"), results)
    written["EIG"] = out / f"{label}.EIG{suffix}"
    if restart_formats:
        obs = results.observables
        have = results.forces_computed
        written.update(
            write_restart_files(
                out, label, results.structure, results.basis, results.pattern, results.overlap, results.scf_state,
                results.config, forces_ha_per_bohr=obs.forces_ha_per_bohr if have else None,
                stress_ha_per_bohr3=obs.stress_ha_per_bohr3 if have else None, k_grid=results.k_grid,
                formats=restart_formats,
            )
        )
    if band_lines and band_lines.get("rows"):
        path, counts = band_lines_path(
            band_lines["rows"], band_lines["scale"], band_lines["lattice_constant_bohr"],
            results.structure.reciprocal_cell,
        )
        write_bands(target("bands"), results.band_structure(path, counts))
        written["bands"] = out / f"{label}.bands{suffix}"
    if analysis:
        extra, lines = write_analysis_outputs(results, out, analysis, suffix)
        written.update(extra)
        if notes is not None:
            notes.extend(lines)
    (out / f"{label}.json").write_text(json.dumps(results.to_dict(), indent=2) + "\n", encoding="utf-8")
    written["json"] = out / f"{label}.json"
    return written


__all__ = [
    "band_lines_path",
    "fortran_e",
    "write_analysis_outputs",
    "write_bands",
    "write_dos",
    "write_eigenvalues",
    "write_forces",
    "write_outputs",
    "write_pdos",
]
