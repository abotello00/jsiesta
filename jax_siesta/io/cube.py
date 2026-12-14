r"""Gaussian cube and XCrySDen XSF files for fields on a periodic mesh.

Theory:
    A cube file holds one scalar field on a parallelepiped grid in atomic units: two comment lines; the number of
    atoms and the origin; for each of the three axes the number of points and the voxel vector (Bohr, positive
    count); one line per atom ``Z  charge  x y z`` (Bohr); then the values with the first index outermost and the
    third innermost, a new line after every run of the third index. For a periodic cell the voxel vectors are
    :math:`\mathbf{a}_\alpha / N_\alpha`, so non-orthogonal cells need no resampling. XSF stores the same field as a
    "general grid" over the closed cell (the first point repeated at the end of every axis, ``N + 1`` values),
    first index fastest, with lengths in Angstrom.

Algorithm:
    Plain text formatting with NumPy (six values per line, ``%14.6E``); a reader for the cube files written
    here (and for standard cube files with a positive number of atoms).

Invariants:
    - ``read_cube(write_cube(f))`` returns the array, the cell, the atoms and the origin to the printed precision
      (seven significant digits).
    - No unit conversion of the values: the caller states their units in the comment line.

SIESTA Mapping:
    The output of SIESTA's utilities ``grid2cube`` / ``g2c_ng`` and ``rho2xsf``; SIESTA itself writes the binary
    ``.RHO``-type files, which jsiesta does not.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from jax_siesta.core.types import BOHR_TO_ANGSTROM


def write_cube(
    path: str | Path,
    values: Any,
    cell_rows_bohr: Any,
    atomic_numbers: Sequence[int],
    positions_bohr: Any,
    comment: str = "jsiesta",
    nuclear_charges: Sequence[float] | None = None,
    origin_bohr: Any = (0.0, 0.0, 0.0),
) -> Path:
    """Write one field ``(N1, N2, N3)`` as a Gaussian cube file.

    Theory:
        See the module description; point ``(i1, i2, i3)`` lies at
        ``origin + i1 a1/N1 + i2 a2/N2 + i3 a3/N3``.

    Algorithm:
        Header, voxel vectors ``a_i / N_i``, atoms, then ``values[i1, i2, :]`` in lines of six numbers for every
        ``(i1, i2)``.

    Parameters:
        path: File name.
        values: Field ``(N1, N2, N3)``.
        cell_rows_bohr: Lattice vectors as rows (Bohr).
        atomic_numbers: Atomic number of each atom.
        positions_bohr: Cartesian positions ``(n_atoms, 3)`` (Bohr).
        comment: First comment line. The second one states the loop order in the ``OUTER LOOP: X, MIDDLE
            LOOP: Y, INNER LOOP: Z`` form that ASE and VMD parse (X, Y, Z standing for the voxel axes 1, 2, 3).
        nuclear_charges: Second column of the atom lines (default the atomic numbers); jsiesta writes the
            valence charges.
        origin_bohr: Position of the point ``(0, 0, 0)``.

    Returns:
        The path written.

    Invariants:
        Raises ``ValueError`` when ``values`` is not three-dimensional.

    SIESTA Mapping:
        ``grid2cube``.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 3:
        raise ValueError(f"write_cube: a three-dimensional array is needed, got shape {v.shape}.")
    cell = np.asarray(cell_rows_bohr, dtype=np.float64).reshape(3, 3)
    pos = np.asarray(positions_bohr, dtype=np.float64).reshape(-1, 3)
    charges = list(atomic_numbers) if nuclear_charges is None else list(nuclear_charges)
    origin = np.asarray(origin_bohr, dtype=np.float64)
    lines = [comment.replace("\n", " ")[:200], "OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z"]
    lines.append(f"{len(pos):5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}")
    for i in range(3):
        step = cell[i] / v.shape[i]
        lines.append(f"{v.shape[i]:5d}{step[0]:12.6f}{step[1]:12.6f}{step[2]:12.6f}")
    for z, q, r in zip(atomic_numbers, charges, pos, strict=True):
        lines.append(f"{int(z):5d}{float(q):12.6f}{r[0]:12.6f}{r[1]:12.6f}{r[2]:12.6f}")
    n3 = v.shape[2]
    rows = v.reshape(-1, n3)
    full, rest = divmod(n3, 6)
    body: list[str] = []
    fmt6 = "%14.6E" * 6
    for row in rows:
        if full:
            body.extend(fmt6 % tuple(chunk) for chunk in row[: 6 * full].reshape(full, 6))
        if rest:
            body.append(("%14.6E" * rest) % tuple(row[6 * full :]))
    path = Path(path)
    path.write_text("\n".join(lines + body) + "\n", encoding="utf-8")
    return path


def read_cube(path: str | Path) -> dict[str, Any]:
    """Read a Gaussian cube file (positive atom count, values in one block).

    Theory:
        The inverse of ``write_cube``.

    Algorithm:
        Parses the header (atom count, origin, three axes, atoms) and reshapes the remaining numbers to
        ``(N1, N2, N3)`` in C order (third index fastest).

    Parameters:
        path: File name.

    Returns:
        ``{"values", "cell_rows_bohr", "origin_bohr", "atomic_numbers", "nuclear_charges", "positions_bohr",
        "comments"}``; the cell is ``N_i`` times the voxel vectors.

    Invariants:
        Raises ``ValueError`` for a negative atom count (molecular-orbital cube files) or a wrong number of values.

    SIESTA Mapping:
        None.
    """
    text = Path(path).read_text(encoding="utf-8").splitlines()
    comments = text[:2]
    head = text[2].split()
    n_at = int(head[0])
    if n_at < 0:
        raise ValueError(f"{path}: cube files with orbital data (negative atom count) are not read.")
    origin = np.array([float(x) for x in head[1:4]])
    shape, cell = [], np.zeros((3, 3))
    for i in range(3):
        tok = text[3 + i].split()
        shape.append(int(tok[0]))
        cell[i] = np.array([float(x) for x in tok[1:4]]) * int(tok[0])
    atoms = [text[6 + i].split() for i in range(n_at)]
    data = np.array(" ".join(text[6 + n_at :]).split(), dtype=np.float64)
    if data.size != int(np.prod(shape)):
        raise ValueError(f"{path}: {data.size} values for a {shape} mesh.")
    return {
        "values": data.reshape(shape),
        "cell_rows_bohr": cell,
        "origin_bohr": origin,
        "atomic_numbers": [int(a[0]) for a in atoms],
        "nuclear_charges": [float(a[1]) for a in atoms],
        "positions_bohr": np.array([[float(x) for x in a[2:5]] for a in atoms]).reshape(-1, 3),
        "comments": comments,
    }


def write_xsf(
    path: str | Path,
    values: Any,
    cell_rows_bohr: Any,
    atomic_numbers: Sequence[int],
    positions_bohr: Any,
    comment: str = "jsiesta",
    nuclear_charges: Sequence[float] | None = None,
) -> Path:
    """Write one periodic field as an XSF file with a ``DATAGRID_3D`` block (lengths in Angstrom).

    Theory:
        XSF's general grid spans the closed cell: ``N_i + 1`` points per axis, the last equal to the first
        (periodic images), values with the first index fastest.

    Algorithm:
        ``CRYSTAL``, ``PRIMVEC`` and ``PRIMCOORD`` in Angstrom, then the grid padded periodically and written in
        Fortran order, six values per line.

    Parameters:
        path: File name.
        values: Field ``(N1, N2, N3)``.
        cell_rows_bohr: Lattice vectors as rows (Bohr).
        atomic_numbers: Atomic numbers.
        positions_bohr: Positions ``(n_atoms, 3)`` (Bohr).
        comment: Name of the data block (a comment line is written too).
        nuclear_charges: Unused (accepted for the same call as ``write_cube``).

    Returns:
        The path written.

    Invariants:
        The data block has ``(N1+1)(N2+1)(N3+1)`` values; the values are not converted.

    SIESTA Mapping:
        ``rho2xsf``.
    """
    del nuclear_charges
    v = np.asarray(values, dtype=np.float64)
    cell = np.asarray(cell_rows_bohr, dtype=np.float64).reshape(3, 3) * BOHR_TO_ANGSTROM
    pos = np.asarray(positions_bohr, dtype=np.float64).reshape(-1, 3) * BOHR_TO_ANGSTROM
    padded = np.pad(v, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    flat = padded.ravel(order="F")
    lines = [f"# {comment.replace(chr(10), ' ')[:200]}", "CRYSTAL", "PRIMVEC"]
    lines += [f"  {a[0]:14.8f} {a[1]:14.8f} {a[2]:14.8f}" for a in cell]
    lines += ["PRIMCOORD", f"  {len(pos)} 1"]
    lines += [f"  {int(z):3d} {r[0]:14.8f} {r[1]:14.8f} {r[2]:14.8f}" for z, r in zip(atomic_numbers, pos, strict=True)]
    lines += ["BEGIN_BLOCK_DATAGRID_3D", "  jsiesta", "  BEGIN_DATAGRID_3D_jsiesta"]
    lines.append("  " + " ".join(str(n) for n in padded.shape))
    lines.append("  0.0 0.0 0.0")
    lines += [f"  {a[0]:14.8f} {a[1]:14.8f} {a[2]:14.8f}" for a in cell]
    for i in range(0, flat.size, 6):
        lines.append(" ".join(f"{x:.6E}" for x in flat[i : i + 6]))
    lines += ["  END_DATAGRID_3D", "END_BLOCK_DATAGRID_3D"]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


__all__ = ["read_cube", "write_cube", "write_xsf"]
