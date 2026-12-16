r"""Text report of a run, laid out like a SIESTA output.

Theory:
    A calculation should state what it did: the species and their basis, the size of the problem, the progress
    of the self-consistent cycle, and the final energies, forces and stress with their units.

Algorithm:
    Pure formatting functions returning lists of lines; ``Calculation.run`` sends them to its ``log`` argument
    and the ``jsiesta`` command prints them. Quantities are converted to SIESTA's output units (eV, Ang, Ry).

Invariants:
    - No function here changes or computes physics; they only format.
    - Lines carry the prefix ``jsiesta:`` where SIESTA writes ``siesta:``. The layout is similar to SIESTA's, not
      identical: tools that parse SIESTA output should read ``<SystemLabel>.json`` or the SIESTA-format files.

SIESTA Mapping:
    The standard output of ``siesta`` (``siesta_init`` header, ``scf:`` lines, ``siesta_analysis`` summary).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from jax_siesta.app.basis import describe_species
from jax_siesta.app.provenance import provenance_lines
from jax_siesta.core.types import BOHR_TO_ANGSTROM, HARTREE_TO_EV, KB_HARTREE_PER_KELVIN
from jax_siesta.grid.electrostatics import E_BOHR_TO_DEBYE
from jax_siesta.grid.mesh import siesta_mesh_cutoff_ry
from jax_siesta.scf.occupations import occupation_label

if TYPE_CHECKING:
    from jax_siesta.app.calculation import Calculation, Results

SCF_HEADER = "        iscf     Eharris(eV)        E_KS(eV)     FreeEng(eV)     dDmax    dHmax(eV)    Ef(eV)"
_SPIN_NAME = {1: "none", 2: "polarized (collinear)", 4: "non-collinear", 8: "spin-orbit"}
EV_PER_ANG3_TO_KBAR = 1602.1766208


def header_lines(
    calc: Calculation, warnings: list[str] | None = None, provenance: dict[str, Any] | None = None
) -> list[str]:
    """Opening lines of a run: program, provenance, input file, warnings, options in effect, species and basis.

    Theory:
        Records the inputs that define the calculation, including the defaults the user did not set, and warns
        about input the program did not use, so that a keyword that jsiesta does not implement is never silently
        dropped.

    Algorithm:
        Formats the provenance block (``provenance_lines``), ``calc.info`` (from ``Calculation.from_fdf`` /
        ``from_structure``), ``calc.settings_in_effect()`` and ``describe_species`` of every species (with the
        projector line, which says whether the species has spin-orbit coupling).

    Parameters:
        calc: The calculation about to run.
        warnings: Warnings to print (default ``calc.info["warnings"]``).
        provenance: Record of ``collect_provenance``; its compact block follows the first line (none when
            ``None``).

    Returns:
        Lines without trailing newlines.

    Invariants:
        Every warning appears in a ``WARNING`` line; defaults are marked with ``*``.

    SIESTA Mapping:
        The header, ``redata`` and ``<basis_specs>`` sections of a SIESTA output.
    """
    from jax_siesta import __version__

    info = calc.info
    lines = [
        f"jsiesta {__version__}: static Kohn-Sham calculation (JAX + C++ implementation of the SIESTA method)",
        "",
    ]
    if provenance:
        lines += provenance_lines(provenance) + [""]
    if info.get("input_file"):
        lines.append(f"jsiesta: input file    {info['input_file']}")
    if info.get("run_dir"):
        lines.append(f"jsiesta: run directory {info['run_dir']}")
    lines.append(f"jsiesta: system label  {calc.label}")
    for msg in (info.get("warnings", []) if warnings is None else warnings):
        lines.append(f"jsiesta: WARNING: {msg}")
    lines += [""] + options_lines(calc.settings_in_effect())
    lines += ["", "jsiesta: species and basis sets"]
    for lbl, sp in calc.species.items():
        binfo = info.get("basis", {}).get(lbl, {})
        if binfo.get("pseudopotential"):
            lines.append(f"  {lbl}: pseudopotential {binfo['pseudopotential']}")
        if binfo.get("source") not in (None, "generated"):
            lines.append(f"  {lbl}: basis read from {binfo['source']}")
        lines += describe_species(sp, calc.config.nspin)
    return lines


def options_lines(settings: dict[str, dict[str, Any]]) -> list[str]:
    """The block "options in effect" of the header, with defaults marked ``*``.

    Theory:
        A calculation is reproducible only when every option that shaped it is on record, those left at their
        default included.

    Algorithm:
        Formats ``Calculation.settings_in_effect()`` in groups (basis, functional, mesh, sampling, spin,
        occupations, mixer, eigensolver, convergence, symmetry).

    Parameters:
        settings: Result of ``Calculation.settings_in_effect``.

    Returns:
        Lines without trailing newlines.

    Invariants:
        One line per group; an option taken from the defaults carries a ``*``.

    SIESTA Mapping:
        The ``redata`` echo of a SIESTA output.
    """

    def v(name: str, fmt: str = "{}", mark: bool = True) -> str:
        item = settings.get(name, {"value": None, "source": "input"})
        value = item["value"]
        if isinstance(value, bool):
            text = "on" if value else "off"
        else:
            text = "-" if value is None else (fmt.format(value) if not isinstance(value, str) else value)
        return text + (" *" if mark and item["source"] == "default" else "")

    nspin = int(settings.get("nspin", {"value": 1})["value"])
    spin_name = _SPIN_NAME.get(nspin, "?")
    mesh = v("mesh_cutoff_ry", "{:.2f} Ry")
    if settings.get("mesh_sizes", {}).get("value"):
        mesh += f" (fixed mesh {' x '.join(str(n) for n in settings['mesh_sizes']['value'])})"
    k = settings.get("k_grid", {}).get("value") or [1, 1, 1]
    k_src = " *" if settings.get("k_grid", {}).get("source") == "default" else ""
    shift = settings.get("k_shift", {}).get("value") or [0.0, 0.0, 0.0]
    split_h = settings.get("split_norm_h", {}).get("value")
    occ = str(settings.get("occupation_function", {"value": "fd"})["value"]).lower()
    occ_text = {"fd": "Fermi-Dirac (FD)", "gaussian": "Gaussian (MP order 0)", "cold": "cold smearing (Cold)"}.get(
        occ, f"Methfessel-Paxton (MP) order {v('mp_order', mark=False)}"
    ) + (" *" if settings.get("occupation_function", {}).get("source") == "default" else "")
    fixed = settings.get("fixed_spin_moment", {}).get("value")
    charge = settings.get("net_charge", {}).get("value") or 0.0
    charge_text = v("net_charge", "{:g} e") + (
        f" (with a uniform compensating background of {-float(charge):+g} e)" if charge else ""
    )
    e_field = settings.get("external_field_v_ang", {}).get("value")
    field_text = (
        "(" + ", ".join(f"{x:g}" for x in e_field) + ") V/Ang" if e_field is not None else v("external_field_v_ang")
    )
    q0sq = float(settings.get("kerker_q0sq_ry", {}).get("value") or 0.0)
    kerker_text = (
        f"Kerker on the mesh potential, q0^2 {v('kerker_q0sq_ry', '{:g} Ry')}, floor {v('kerker_floor', '{:g}')}"
        if q0sq > 0.0
        else "none" + (" *" if settings.get("kerker_q0sq_ry", {}).get("source") == "default" else "")
    )
    gcs = settings.get("grid_cell_sampling", {}).get("value") or []
    gcs_text = (
        f"{len(gcs)} displacement(s) + origin, averaged "
        + ("in every SCF iteration" if settings.get("grid_cell_sampling_scf", {}).get("value", True) else
           "after the SCF (forces not derivatives of the energy)")
        if gcs
        else "none" + (" *" if settings.get("grid_cell_sampling", {}).get("source") == "default" else "")
    )
    spin_extra = ""
    if nspin > 1:
        spin_extra = (
            f"; fixed moment N_up - N_down = {fixed:g} Bohr magnetons" if fixed is not None else ""
        ) + f"; initial moments {v('initial_moments')}"
    return [
        "jsiesta: options in effect (* = default):",
        f"  basis              {v('basis')}, PAO.EnergyShift {v('energy_shift_ry', '{:g} Ry')}, "
        f"PAO.SplitNorm {v('split_norm', '{:g}')}" + (f", PAO.SplitNormH {split_h:g}" if split_h is not None else ""),
        f"  functional         {v('xc_functional')}, dispersion {v('dispersion')}",
        f"  mesh cutoff        {mesh} requested",
        f"  grid-cell sampling {gcs_text}",
        f"  k-grid             {k[0]} x {k[1]} x {k[2]}{k_src}, shift ({shift[0]:g}, {shift[1]:g}, {shift[2]:g})",
        f"  spin               {spin_name} (nspin {v('nspin')})" + spin_extra,
        f"  net charge         {charge_text}",
        f"  slab corrections   dipole correction {v('slab_dipole_correction')}, external field {field_text}",
        f"  occupations        {occ_text}, width k_B T = {v('electronic_temperature_ev', '{:.5f} eV', mark=False)} "
        f"= {v('electronic_temperature_k', '{:.1f} K')}",
        f"  mixer              {v('mixer_variant')} on {v('mix_target')}, weight {v('mix_weight', '{:g}')}, "
        f"history {v('mix_history')}",
        f"  preconditioner     {kerker_text}",
        f"  eigensolver        {v('eigensolver')}, states {v('eigenstates')}",
        f"  convergence        dDmax {v('d_tol', '{:.1e}')}, dHmax {v('h_tol_ev', '{:.2e} eV')}, "
        f"dE {v('e_tol_ha', '{:.1e} Ha')}, at most {v('max_scf_iterations')} iterations, "
        f"must converge {v('must_converge')}",
        f"  symmetry           {v('use_symmetry')}",
    ]


def check_lines(rep: Any) -> list[str]:
    """What ``jsiesta --check`` prints after the header: the set-up of the calculation and its estimated cost.

    Theory:
        The quantities that decide whether an input is right (cell, closest atoms, electrons) and whether it fits
        the machine (orbitals, k-points, mesh, memory).

    Algorithm:
        Formats a ``CheckReport``.

    Parameters:
        rep: ``CheckReport`` from ``Calculation.check``.

    Returns:
        Lines without trailing newlines.

    Invariants:
        The memory line states that it is an estimate and gives its formula.

    SIESTA Mapping:
        The set-up lines of a SIESTA output, before the first SCF iteration.
    """
    mem = rep.memory_bytes
    lines = ["", "jsiesta: --check: set-up without SCF", "jsiesta: unit cell vectors (Ang):"]
    lines += [f"    {a[0]:12.6f} {a[1]:12.6f} {a[2]:12.6f}" for a in rep.cell_ang]
    lines += [
        f"jsiesta: cell volume              : {rep.volume_ang3:.4f} Ang**3",
        f"jsiesta: atoms                    : {rep.n_atoms} ("
        + ", ".join(f"{n} {lbl}" for lbl, n in rep.species.items()) + ")",
        f"jsiesta: closest atoms            : {rep.min_distance_ang:.4f} Ang (atoms {rep.closest_pair[0]} and "
        f"{rep.closest_pair[1]}, periodic images included)",
        f"jsiesta: orbitals, projectors     : {rep.n_orbitals}, {rep.n_projectors}",
        f"jsiesta: electrons                : {rep.n_electrons:.4f}",
        f"jsiesta: sparse pattern           : {rep.n_edges} orbital pairs (edges)",
        f"jsiesta: k-points                 : {rep.k_grid[0]} x {rep.k_grid[1]} x {rep.k_grid[2]}, shift "
        f"({rep.k_shift[0]:g}, {rep.k_shift[1]:g}, {rep.k_shift[2]:g}), {rep.n_kpoints} k-points (before any "
        "symmetry reduction)",
        f"jsiesta: mesh                     : {rep.mesh_shape[0]} x {rep.mesh_shape[1]} x {rep.mesh_shape[2]}, "
        f"cutoff {rep.mesh_cutoff_ry:.2f} Ry (requested {rep.requested_mesh_cutoff_ry:.2f} Ry)",
        f"jsiesta: functional               : {rep.functional}",
        f"jsiesta: compiled library         : {rep.library_path} (Libxc {'yes' if rep.has_libxc else 'no'}, "
        f"CUDA {'yes' if rep.has_cuda else 'no'})",
        f"jsiesta: peak memory (estimate)   : {_size(mem['total'])} (dense solve {_size(mem['dense'])}, mesh "
        f"arrays {_size(mem['grid'])}, orbital values on the mesh {_size(mem['grid_plan'])}, sparse "
        f"{_size(mem['sparse'])})",
        f"jsiesta:   rough estimate, within a factor of about two; formula: {mem['formula']}",
    ]
    lines += warning_block(list(rep.warnings))
    lines += ["", "jsiesta: --check: the input is valid; no SCF was run"]
    return lines


def _size(n_bytes: float) -> str:
    """A byte count in MiB or GiB."""
    mib = n_bytes / 1024.0**2
    return f"{mib:.1f} MiB" if mib < 1024.0 else f"{mib / 1024.0:.2f} GiB"


def warning_block(warnings: list[str]) -> list[str]:
    """The list of warnings repeated at the end of the output.

    Theory:
        Warnings printed only in the header scroll away above the SCF table; the end of the output repeats them.

    Algorithm:
        One line per warning under a heading; nothing when there are none.

    Parameters:
        warnings: Messages.

    Returns:
        Lines without trailing newlines.

    Invariants:
        Empty for no warnings.

    SIESTA Mapping:
        None; SIESTA prints its warnings once, where they arise.
    """
    if not warnings:
        return []
    return ["", f"jsiesta: warnings ({len(warnings)}):"] + [f"jsiesta: WARNING: {msg}" for msg in warnings]


def system_lines(
    calc: Calculation, basis: Any, pattern: Any, kmesh: Any, mesh_shape: tuple[int, int, int], sym_proj: Any
) -> list[str]:
    """Description of the system after set-up: cell, atoms, problem size, sampling and options.

    Theory:
        The cost and accuracy of the run follow from the number of orbitals, of k-points and of mesh points, and
        from the options that control the physics (functional, spin, temperature).

    Algorithm:
        Formats the structure in Angstrom and the sizes of the set-up objects; the mesh cutoff printed is the
        one the chosen mesh actually gives (SIESTA's definition).

    Parameters:
        calc: The calculation.
        basis: ``BasisData`` of the structure.
        pattern: ``SparsePattern``.
        kmesh: ``KPointMesh`` in use (irreducible when symmetry is on).
        mesh_shape: Real-space mesh.
        sym_proj: Symmetry engine or ``None``.

    Returns:
        Lines without trailing newlines.

    Invariants:
        Lengths are printed in Angstrom, the mesh cutoff in Ry.

    SIESTA Mapping:
        ``outcell``, ``outcoor``, ``siesta: k-grid``, ``InitMesh`` lines of a SIESTA output.
    """
    st, cfg = calc.structure, calc.config
    cell = np.asarray(st.cell, dtype=np.float64).T * BOHR_TO_ANGSTROM
    pos = np.asarray(st.positions, dtype=np.float64) * BOHR_TO_ANGSTROM
    lines = ["", "jsiesta: unit cell vectors (Ang):"]
    lines += [f"    {v[0]:12.6f} {v[1]:12.6f} {v[2]:12.6f}" for v in cell]
    lines.append(f"jsiesta: cell volume = {abs(np.linalg.det(cell)):.4f} Ang**3")
    lines.append("jsiesta: atomic coordinates (Ang) and species:")
    for ia in range(st.n_atoms):
        lines.append(
            f"    {pos[ia, 0]:12.6f} {pos[ia, 1]:12.6f} {pos[ia, 2]:12.6f}  {st.species_labels[st.species_indices[ia]]:<6s}{ia + 1:6d}"
        )
    n_el = float(basis.total_valence_electrons) - cfg.net_charge
    lines += [
        "",
        f"jsiesta: atoms, orbitals, projectors: {st.n_atoms:6d} {basis.n_orb:6d} {basis.n_kb:6d}",
        f"jsiesta: electrons                  : {n_el:.4f}",
        f"jsiesta: non-zero matrix elements   : {pattern.n_edges}",
        f"jsiesta: functional                 : {cfg.xc_functional}"
        + (f" + {cfg.dispersion}" if cfg.dispersion.lower() != "none" else ""),
        f"jsiesta: spin                       : {_SPIN_NAME[cfg.nspin]}",
        f"jsiesta: electronic temperature     : {cfg.electronic_temp_ha / KB_HARTREE_PER_KELVIN:.1f} K "
        f"(smearing width {cfg.electronic_temp_ha * HARTREE_TO_EV:.5f} eV, "
        f"{occupation_label(cfg.occupation_function, cfg.mp_order)})"
        + (f"; fixed spin moment {cfg.fixed_spin_moment:g} Bohr magnetons" if cfg.fixed_spin_moment is not None else ""),
        f"jsiesta: k-grid                     : {calc.k_grid[0]} x {calc.k_grid[1]} x {calc.k_grid[2]}, "
        f"{kmesh.n_k} k-points"
        + (" (irreducible)" if getattr(kmesh, "is_ibz", False) else "")
        + (" (time-reversal pairs folded)" if getattr(kmesh, "used_time_reversal", False) and not getattr(kmesh, "is_ibz", False) else ""),
        f"jsiesta: mesh                       : {mesh_shape[0]} x {mesh_shape[1]} x {mesh_shape[2]}, "
        f"cutoff {siesta_mesh_cutoff_ry(st.cell, mesh_shape):.2f} Ry (requested {cfg.mesh_cutoff_ry:.2f} Ry)",
    ]
    if sym_proj is not None:
        lines.append(f"jsiesta: symmetry                   : {sym_proj.n_ops} operations ({sym_proj.subgroup_label})")
    lines.append(
        f"jsiesta: SCF                        : mix {cfg.mix_target}, {cfg.mixer_variant}"
        + (f" (Kerker q0^2 {cfg.kerker_q0sq_ry:g} Ry, floor {cfg.kerker_floor:g})" if cfg.kerker_q0sq_ry > 0.0 else "")
        + ", tolerances dDmax "
        f"{cfg.d_tol:.1e}, dHmax {cfg.h_tol_ha * HARTREE_TO_EV:.1e} eV, max {cfg.max_scf_iterations} iterations"
    )
    return lines


def scf_line(rec: dict[str, float]) -> str:
    """One line of the SCF table from a ``run_scf`` callback record.

    Theory:
        The Harris and Kohn-Sham energies approach each other and the changes of the density matrix and of the
        Hamiltonian go to zero as the cycle converges.

    Algorithm:
        Converts Hartree to eV and formats in the column order of ``SCF_HEADER``.

    Parameters:
        rec: Record with ``iteration``, ``harris_energy_ha``, ``free_energy_ha``, ``d_max``, ``h_max_ha``,
            ``fermi_level_ha``.

    Returns:
        The formatted line.

    Invariants:
        During the cycle jsiesta tracks the free energy; the E_KS column shows the same value until the final
        evaluation separates the two.

    SIESTA Mapping:
        The ``scf:`` lines of a SIESTA output.
    """
    ev = HARTREE_TO_EV
    return (
        f"   scf: {int(rec['iteration']):4d} {rec['harris_energy_ha'] * ev:15.6f} {rec['free_energy_ha'] * ev:15.6f} "
        f"{rec['free_energy_ha'] * ev:15.6f} {rec['d_max']:9.6f} {rec['h_max_ha'] * ev:11.6f} "
        f"{rec['fermi_level_ha'] * ev:10.6f}"
    )


def final_lines(results: Results) -> list[str]:
    """Final section: convergence, energy terms, forces, stress, pressure, spin moments and timings.

    Theory:
        The energy is evaluated once more at the output density matrix of the last iteration; forces and stress
        are its derivatives at fixed density and energy-density matrices.

    Algorithm:
        Formats ``Results`` in eV, eV/Ang and eV/Ang**3; the stress tensor and the pressure also in kBar (and the
        pressure in GPa). Then the frontier levels on the SCF k-points, the Mulliken populations and charges of
        the atoms (always; per orbital for ``mulliken_level`` >= 1, bond overlap populations for level 2),
        Hirshfeld charges when computed, the spin moments and the timings.

    Parameters:
        results: Outcome of ``Calculation.run``.

    Returns:
        Lines without trailing newlines.

    Invariants:
        A run that did not converge is flagged in the first lines of the section; the warnings of the run are
        repeated at its end.

    SIESTA Mapping:
        ``siesta: Final energy (eV)``, ``siesta: Atomic forces``, ``siesta: Stress tensor``, ``siesta: Pressure``.
    """
    e = results.energies_ev
    lines = [""]
    if results.converged:
        lines.append(f"SCF cycle converged after {results.n_iterations} iterations")
    else:
        lines.append(
            f"jsiesta: WARNING: SCF did NOT converge in {results.n_iterations} iterations "
            f"({results.observables.outcome}); the results below are not self-consistent"
        )
    lines += [
        "",
        "jsiesta: Final energy (eV):",
        f"jsiesta:       Kinetic = {e['kinetic']:18.6f}",
        f"jsiesta:  Neutral atom = {e['neutral_atom']:18.6f}",
        f"jsiesta:     Non-local = {e['nonlocal']:18.6f}",
        f"jsiesta:       Hartree = {e['hartree']:18.6f}",
        f"jsiesta:    Exch.-corr = {e['xc']:18.6f}",
    ]
    if e["exact_exchange"] != 0.0:
        lines.append(f"jsiesta:  Exact exch. = {e['exact_exchange']:18.6f}")
    if results.config.dispersion.lower() != "none":
        lines.append(f"jsiesta:    Dispersion = {e['dispersion']:18.6f}")
    if "dipole_correction" in e:
        lines.append(f"jsiesta:   Dipole corr = {e['dipole_correction']:18.6f}")
    if "madelung_correction" in e:
        lines.append(f"jsiesta:      Madelung = {e['madelung_correction']:18.6f}")
    lines += [
        f"jsiesta:   -T*S (el.)  = {e['entropy_term']:18.6f}",
        f"jsiesta:        Harris = {e['harris']:18.6f}",
        f"jsiesta:         Total = {e['total']:18.6f}",
        f"jsiesta:       FreeEng = {e['free']:18.6f}",
        f"jsiesta:  E(sigma->0)  = {e['extrapolated']:18.6f}",
        f"jsiesta:         Fermi = {results.fermi_level_ev:18.6f}",
    ]
    if "madelung_correction" in e:
        lines.append(f"jsiesta: Total without Madelung correction = {e['total_uncorrected']:.6f} eV")
    lines += grid_cell_sampling_lines(results)
    lines += dipole_lines(results)
    levels = results.fermi_levels_ev
    if levels is not None:
        lines += [
            f"jsiesta:      Fermi_up = {levels[0]:18.6f}",
            f"jsiesta:      Fermi_dn = {levels[1]:18.6f}",
            f"jsiesta:   up - down   = {levels[0] - levels[1]:18.6f}  (= 2B, dF/dm = {0.5 * (levels[0] - levels[1]):.6f} "
            f"eV per Bohr magneton at fixed m = {results.config.fixed_spin_moment:g})",
        ]
    if not results.forces_computed:
        lines += [
            "",
            "jsiesta: Forces and stress were not computed (JSiesta.ForcesAndStress F / compute_forces_stress=False).",
        ]
        return lines + _analysis_lines(results) + _spin_and_timing_lines(results)
    forces = results.forces_ev_ang
    stress = results.stress_ev_ang3
    lines += [
        "",
        "jsiesta: Atomic forces (eV/Ang):",
    ]
    lines += [f"jsiesta: {ia + 1:6d} {f[0]:12.6f} {f[1]:12.6f} {f[2]:12.6f}" for ia, f in enumerate(forces)]
    lines.append("jsiesta: " + "-" * 46)
    tot = forces.sum(axis=0)
    lines.append(f"jsiesta:    Tot {tot[0]:12.6f} {tot[1]:12.6f} {tot[2]:12.6f}")
    lines.append(f"jsiesta:    Max {np.abs(forces).max():12.6f}")
    lines += ["", "jsiesta: Stress tensor (static) (eV/Ang**3):"]
    lines += [f"jsiesta: {row[0]:14.6f} {row[1]:14.6f} {row[2]:14.6f}" for row in stress]
    lines += ["", "jsiesta: Stress tensor (static) (kBar):"]
    lines += [
        f"jsiesta: {row[0] * EV_PER_ANG3_TO_KBAR:14.4f} {row[1] * EV_PER_ANG3_TO_KBAR:14.4f} "
        f"{row[2] * EV_PER_ANG3_TO_KBAR:14.4f}"
        for row in stress
    ]
    p_ev = -np.trace(stress) / 3.0
    lines += [
        "",
        f"jsiesta: Pressure (static): {p_ev * EV_PER_ANG3_TO_KBAR:14.6f} kBar  = {results.pressure_gpa:.6f} GPa",
    ]
    spread = results.observables.grid_cell_force_spread_ha_per_bohr
    if spread is not None:
        lines.append(
            f"jsiesta: grid-cell sampling: max |sampled mesh force - average| = {spread * HARTREE_TO_EV / BOHR_TO_ANGSTROM:.6f} "
            "eV/Ang"
        )
    return lines + _analysis_lines(results) + _spin_and_timing_lines(results)


def grid_cell_sampling_lines(results: Results) -> list[str]:
    """What grid-cell sampling did to the energy, forces and stress, and whether they are still consistent.

    Theory:
        Grid-cell sampling averages the mesh terms over rigid displacements of the atoms by fractions of a mesh
        cell. Averaged inside the SCF the forces are derivatives of the averaged energy; averaged after the SCF
        (SIESTA's way) they are not, and the report has to say so next to the energy.

    Algorithm:
        Reads ``grid_cell_samples`` and ``grid_cell_sampling_mode`` of ``Results.observables``.

    Parameters:
        results: Outcome of ``Calculation.run``.

    Returns:
        Lines without trailing newlines (none without sampling).

    Invariants:
        The mode ``post_scf`` always prints the warning that forces and stress are not derivatives of the energy.

    SIESTA Mapping:
        The ``grdsam: Grid-cell sampling`` lines of a SIESTA output.
    """
    obs = results.observables
    if obs.grid_cell_sampling_mode == "off":
        return []
    n = int(obs.grid_cell_samples)
    if obs.grid_cell_sampling_mode == "scf":
        return [
            f"jsiesta: grid-cell sampling: mesh terms averaged over {n} positions of the atoms relative to the mesh "
            "in every SCF iteration; forces and stress are derivatives of this energy",
        ]
    return [
        f"jsiesta: grid-cell sampling: mesh terms of energy, forces and stress averaged over {n} positions of the "
        "atoms relative to the mesh at the final density matrix (JSiesta.Grid.CellSampling.SCF F, as SIESTA)",
        "jsiesta: NOTE: in this mode the forces and stress are NOT derivatives of the energy above (the density "
        "matrix is self-consistent for the undisplaced mesh only)",
    ]


def dipole_lines(results: Results) -> list[str]:
    r"""The dipole moment of the cell, for cells with vacuum along at least one lattice vector.

    Theory:
        The dipole is defined along the directions with vacuum only (``jax_siesta.observables.multipoles``); a
        bulk cell prints nothing. With the slab dipole correction or a field, the dipole along the normal and the
        field of the correction (:math:`-4\pi p/\Omega`) are printed as SIESTA does.

    Algorithm:
        Formats ``Results.dipole`` in Debye and e Ang; undefined components are shown as ``-``.

    Parameters:
        results: Outcome of ``Calculation.run``.

    Returns:
        Lines without trailing newlines (none for a bulk cell).

    Invariants:
        The Cartesian components are in the order x, y, z.

    SIESTA Mapping:
        ``siesta: Electric dipole (a.u.)`` and ``(Debye)`` of ``siesta_analysis.F90``; ``Dipole moment in unit
        cell`` and ``Electric field for dipole correction`` of ``dhscf.F``.
    """
    dip = results.dipole
    if dip is None or not dip.defined:
        return []

    def fmt(values: Any) -> str:
        return " ".join(f"{x:12.6f}" if np.isfinite(x) else f"{'-':>12s}" for x in values)

    lines = [
        f"jsiesta: Electric dipole (Debye) = {fmt(dip.vector_debye)}",
        f"jsiesta: Electric dipole (e*Ang) = {fmt(dip.vector_e_ang)}",
    ]
    if not np.all(np.isfinite(dip.vector_e_bohr)):
        names = ", ".join(f"a{i + 1}" for i in dip.vacuum.axes)
        lines.append(f"jsiesta:   (defined along the vacuum direction(s) {names} only; '-' = undefined in a periodic direction)")
    if dip.charge_e != 0.0 and abs(dip.charge_e) > 1e-3:
        lines.append(
            f"jsiesta:   (charged system, {dip.charge_e:+.4f} e: the dipole depends on the origin, taken at the mean "
            "atomic position)"
        )
    obs = results.observables
    elec = results.electrostatics
    if obs.slab_dipole_e_bohr is not None and elec is not None and elec.slab_axis is not None:
        vol = float(abs(np.linalg.det(np.asarray(results.structure.cell, dtype=np.float64))))
        p = float(obs.slab_dipole_e_bohr)
        field = -4.0 * np.pi * p / vol * elec.slab_params[1]
        lines.append(
            f"jsiesta: Dipole moment along the slab normal (a{elec.slab_axis + 1}) = {p * E_BOHR_TO_DEBYE:.6f} Debye"
        )
        if elec.slab_params[1]:
            lines.append(
                f"jsiesta: Electric field of the dipole correction = {field * HARTREE_TO_EV / BOHR_TO_ANGSTROM:.6f} V/Ang"
            )
    return lines


def _k_text(k: Any) -> str:
    """A fractional k-point as ``(k1, k2, k3)``."""
    return "(" + ", ".join(f"{x:.4f}" for x in k) + ")"


def frontier_lines(levels: Any) -> list[str]:
    """The HOMO / LUMO / gap line(s) of the final section.

    Theory:
        On the SCF k-points: highest occupied and lowest empty level, the gap and whether it is direct; metals
        and fractional occupations are named as such.

    Algorithm:
        Formats a ``FrontierLevels``.

    Parameters:
        levels: ``Results.frontier_levels()``.

    Returns:
        Lines without trailing newlines.

    Invariants:
        States that only the SCF k-points were searched.

    SIESTA Mapping:
        None in SIESTA's output.
    """
    n_k = f"{levels.n_kpoints} SCF k-point" + ("s" if levels.n_kpoints != 1 else "")
    if levels.metallic:
        return [
            f"jsiesta: Frontier levels ({n_k}): metallic or fractionally occupied ({levels.n_partial} states with "
            "occupations farther than 0.001 from 0 and 1); no gap"
        ]
    if levels.homo_ev is None or levels.lumo_ev is None:
        which = "no occupied state" if levels.homo_ev is None else "no empty state in the basis"
        return [f"jsiesta: Frontier levels ({n_k}): {which}; no gap"]
    out = [
        f"jsiesta: Frontier levels ({n_k}): HOMO {levels.homo_ev:.4f} eV, LUMO {levels.lumo_ev:.4f} eV, "
        f"gap {levels.gap_ev:.4f} eV"
        + (f" (direct at k = {_k_text(levels.homo_k)})" if levels.is_direct else " (indirect)")
    ]
    if not levels.is_direct:
        direct = (
            f"smallest direct gap {levels.direct_gap_ev:.4f} eV at k = {_k_text(levels.direct_k)}"
            if levels.direct_gap_ev is not None
            else "no k-point has both an occupied and an empty state"
        )
        out.append(f"jsiesta:   HOMO at k = {_k_text(levels.homo_k)}, LUMO at k = {_k_text(levels.lumo_k)}; {direct}")
    return out


def mulliken_lines(pop: Any, level: int = 0, bonds: list[dict[str, Any]] | None = None) -> list[str]:
    """Mulliken table: per atom always, per orbital for ``level >= 1``, bond overlap populations for ``level >= 2``.

    Theory:
        Populations in electrons, net charges (valence charge minus population) in e, spin moments in Bohr
        magnetons.

    Algorithm:
        Formats a ``MullikenPopulations`` (and the output of ``Results.overlap_populations``).

    Parameters:
        pop: ``Results.mulliken()``.
        level: SIESTA's ``WriteMullikenPop`` level (0-3).
        bonds: Overlap populations for level 2 and 3.

    Returns:
        Lines without trailing newlines.

    Invariants:
        The last line of the atom table is the total population.

    SIESTA Mapping:
        ``mulliken: Atomic and Orbital Populations`` (layout not SIESTA's).
    """
    nspin = pop.nspin
    q, charge, mom = pop.atom_populations, pop.atom_charges, pop.atom_moments
    head = "jsiesta: Mulliken populations (electrons), net charges (e)" + (
        " and moments (Bohr magnetons)" if nspin == 2 else ""
    ) + ":"
    lines = ["", head, "jsiesta:   atom species   population      charge" + ("      moment" if nspin == 2 else "")]
    for ia in range(len(q)):
        lines.append(
            f"jsiesta: {ia + 1:6d} {pop.atom_species[ia]:<8s}{q[ia]:12.5f}{charge[ia]:12.5f}"
            + (f"{mom[ia, 2]:12.5f}" if nspin == 2 else "")
        )
    lines.append(f"jsiesta:  total         {q.sum():12.5f}{charge.sum():12.5f}" + (
        f"{mom[:, 2].sum():12.5f}" if nspin == 2 else ""
    ))
    if level >= 1:
        lines += ["", "jsiesta: Mulliken populations per orbital (electrons)" + (
            ", up, down" if nspin == 2 else (", moment mx my mz" if nspin in (4, 8) else "")
        ) + ":"]
        names = pop.orbital_names()
        updown = pop.orbital_spin_populations
        for i, name in enumerate(names):
            extra = ""
            if nspin == 2:
                extra = f"{updown[i, 0]:11.5f}{updown[i, 1]:11.5f}"
            elif nspin in (4, 8):
                extra = "".join(f"{x:11.5f}" for x in pop.orbital_moments[i])
            lines.append(
                f"jsiesta: {i + 1:6d} atom {pop.orbital_atom[i] + 1:4d} {pop.atom_species[pop.orbital_atom[i]]:<6s}"
                f"{name:<16s}{pop.orbital_populations[i]:11.5f}{extra}"
            )
    if level >= 2 and bonds is not None:
        lines += [
            "",
            "jsiesta: Mulliken overlap populations between atoms (electrons; distance in Ang; |n| < 1e-4 not shown):",
        ]
        for rec in bonds:
            if (rec["atom_i"] == rec["atom_j"] and tuple(rec["shift"]) == (0, 0, 0)) or abs(rec["population"]) < 1e-4:
                continue
            t = rec["shift"]
            lines.append(
                f"jsiesta:   {rec['atom_i'] + 1:4d} {rec['atom_j'] + 1:4d} [{t[0]:2d}{t[1]:3d}{t[2]:3d}] "
                f"{rec['distance_bohr'] * BOHR_TO_ANGSTROM:9.4f} {rec['population']:11.5f}"
            )
    if level >= 3:
        lines.append("jsiesta: WriteMullikenPop 3: orbital overlap populations are not produced (level 2 shown).")
    return lines


def _analysis_lines(results: Results) -> list[str]:
    """Frontier levels, Mulliken table and Hirshfeld charges of the final section."""
    lines = [""] + frontier_lines(results.frontier_levels())
    level = int(results.info.get("mulliken_level", 0))
    bonds = results.info.get("overlap_populations") if level >= 2 else None
    lines += mulliken_lines(results.mulliken(), level, bonds)
    hirsh = results.info.get("hirshfeld")
    if hirsh is not None:
        lines += ["", "jsiesta: Hirshfeld populations (electrons) and net charges (e):"]
        lines += [
            f"jsiesta: {ia + 1:6d} {hirsh.atom_species[ia]:<8s}{hirsh.atom_populations[ia]:12.5f}"
            f"{hirsh.atom_charges[ia]:12.5f}"
            for ia in range(len(hirsh.atom_species))
        ]
    return lines


def _spin_and_timing_lines(results: Results) -> list[str]:
    """Spin moments (spin-polarised runs) and the elapsed times, the last part of the final section."""
    lines: list[str] = []
    if results.config.nspin > 1:
        m = results.spin_moment
        lines += [
            "",
            f"jsiesta: Total spin polarization (Bohr magnetons): |S| = {np.linalg.norm(m):.6f}, "
            f"S = ({m[0]:.6f}, {m[1]:.6f}, {m[2]:.6f})",
            "jsiesta: Atomic spin moments (Mulliken, Bohr magnetons):",
        ]
        lines += [
            f"jsiesta: {ia + 1:6d} {a[0]:12.6f} {a[1]:12.6f} {a[2]:12.6f}"
            for ia, a in enumerate(results.atomic_spin_moments)
        ]
    lines += ["", "jsiesta: Elapsed time (s):"]
    stages = {k: v for k, v in results.timings.items() if not k.startswith("scf_")}
    lines += [f"jsiesta:   {name:<20s} {sec:10.2f}" for name, sec in stages.items()]
    first = results.timings.get("scf_first_iteration")
    if first is not None:
        later = results.timings.get("scf_later_iterations_mean")
        lines.append(
            f"jsiesta:   SCF: {results.n_iterations} iterations, the first {first:.2f} s"
            + (f", the others {later:.3f} s on average (the difference is compilation, or loading from the cache)" if later else "")
        )
    return lines + warning_block(list(results.info.get("warnings", [])))


__all__ = [
    "SCF_HEADER",
    "check_lines",
    "final_lines",
    "frontier_lines",
    "header_lines",
    "mulliken_lines",
    "options_lines",
    "scf_line",
    "system_lines",
    "warning_block",
]
