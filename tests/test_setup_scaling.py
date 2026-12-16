"""Set-up scaling: the sparse-pattern builder against the previous algorithm, the grid plan representations against
each other, thread-count independence of the mesh kernels, and the peak memory of a grid-plan build.

The previous pattern builder (per-atom distance rows over all atoms and images, then a global sort of all edges and
their transposes) is kept here verbatim as the reference: the new builder (k-d tree over atom images, atom-pair blocks
placed at their sorted position) must give bitwise identical arrays.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_siesta.core import SCFConfig, Structure
from jax_siesta.core.ffi import load_ffi_library
from jax_siesta.grid import choose_mesh_dimensions
from jax_siesta.grid.mesh import _pack_basis_grid_buffers, rhoofd_differentiable, vmat_differentiable
from jax_siesta.integrals import TwoCenterEvaluator
from jax_siesta.species import PSMLBasisLoader, build_sparse_pattern
from jax_siesta.species.psml import _expand_ranges, _triplet_keys
from device_equality import assert_bitwise_on_cpu, on_gpu

jax.config.update("jax_enable_x64", True)
PSML_DIR = Path(__file__).resolve().parent / "fixtures" / "psml"
Z = {"Si": 14, "O": 8, "H": 1}


def _reference_pattern(structure, basis, extra_edges=None, orbital_range_scale: float = 1.0) -> dict[str, np.ndarray]:  # noqa: ANN001
    """The sparse-pattern builder before the atom-level neighbour search (jsiesta up to D-085), as arrays."""
    cell = np.asarray(structure.cell, dtype=np.float64)
    pos = np.asarray(structure.positions, dtype=np.float64)
    rc_orb = np.asarray(basis.orb_rcut, dtype=np.float64)
    rc_kb = np.asarray(basis.kb_rcut, dtype=np.float64)
    max_rc_orb = float(np.max(rc_orb)) if len(rc_orb) else 0.0
    max_rc_kb = float(np.max(rc_kb)) if len(rc_kb) else 0.0
    scale = float(orbital_range_scale)
    max_interaction_r = max(2.0 * max_rc_orb + 2.0 * max_rc_kb, scale * 2.0 * max_rc_orb)
    inv_cell = np.linalg.inv(cell)
    b_norms = np.linalg.norm(inv_cell, axis=1)
    n_half = [int(np.ceil(max_interaction_r * b_norms[ax])) if structure.pbc[ax] else 0 for ax in range(3)]
    nsc = tuple(2 * h + 1 for h in n_half)
    shifts_list: list[tuple[int, int, int]] = [(0, 0, 0)]
    for s0 in range(-n_half[0], n_half[0] + 1):
        for s1 in range(-n_half[1], n_half[1] + 1):
            for s2 in range(-n_half[2], n_half[2] + 1):
                if (s0, s1, s2) != (0, 0, 0):
                    shifts_list.append((s0, s1, s2))
    box_shifts = np.asarray(shifts_list, dtype=np.int64)
    t_box = np.stack([cell @ np.asarray(t, dtype=np.float64) for t in shifts_list], axis=0)
    n_orb = basis.n_orb
    n_atoms = structure.n_atoms
    orb_atom = np.asarray(basis.orb_atom, dtype=np.int64)
    offs = np.asarray(basis.atom_orb_offsets, dtype=np.int64)
    n_orb_atom = offs[1:] - offs[:-1]
    atom_max_kb = np.zeros(n_atoms, dtype=np.float64)
    if rc_kb.size:
        np.maximum.at(atom_max_kb, np.asarray(basis.kb_atom, dtype=np.int64), rc_kb)
    atom_max_orb = np.zeros(n_atoms, dtype=np.float64)
    if rc_orb.size:
        np.maximum.at(atom_max_orb, orb_atom, rc_orb)
    shifted = pos[:, None, :] + t_box[None, :, :]

    def _dist_row(ia: int) -> np.ndarray:
        d = shifted - pos[ia][None, None, :]
        return np.sqrt(np.einsum("jsa,jsa->js", d, d))

    link_i, link_k, link_s, dist_rows = [], [], [], []
    has_kb = atom_max_kb > 0.0
    for ia in range(n_atoms):
        d_row = _dist_row(ia)
        dist_rows.append(d_row)
        ka, si = np.nonzero((d_row <= (atom_max_orb[ia] + atom_max_kb)[:, None] + 1e-9) & has_kb[:, None])
        link_i.append(np.full(ka.size, ia, dtype=np.int64))
        link_k.append(ka.astype(np.int64))
        link_s.append(si.astype(np.int64))
    l_i = np.concatenate(link_i)
    l_k = np.concatenate(link_k)
    l_t = box_shifts[np.concatenate(link_s)]
    k_order = np.argsort(l_k, kind="stable")
    k_counts = np.bincount(l_k, minlength=n_atoms).astype(np.int64)
    k_offs = np.concatenate(([0], np.cumsum(k_counts)[:-1])).astype(np.int64)
    i_counts = np.bincount(l_i, minlength=n_atoms).astype(np.int64)
    i_offs = np.concatenate(([0], np.cumsum(i_counts)[:-1])).astype(np.int64)
    edge_mu, edge_nu, edge_t = [], [], []
    for ia in range(n_atoms):
        mu_lo, n_mu = int(offs[ia]), int(n_orb_atom[ia])
        if n_mu == 0:
            continue
        mu_loc = np.arange(mu_lo, mu_lo + n_mu, dtype=np.int64)
        d_row = dist_rows[ia]
        ja, si = np.nonzero(d_row <= scale * (atom_max_orb[ia] + atom_max_orb)[:, None] + 1e-9)
        if ja.size:
            grp, nu = _expand_ranges(offs[ja], n_orb_atom[ja])
            dist = d_row[ja[grp], si[grp]]
            mu_b = np.repeat(mu_loc[None, :], nu.size, axis=0)
            keep = dist[:, None] <= scale * (rc_orb[mu_b] + rc_orb[nu][:, None]) + 1e-9
            pr, pc = np.nonzero(keep)
            edge_mu.append(mu_loc[pc])
            edge_nu.append(nu[pr])
            edge_t.append(box_shifts[si[grp[pr]]])
        rows_i = np.arange(i_offs[ia], i_offs[ia] + i_counts[ia], dtype=np.int64)
        if rows_i.size:
            ks = l_k[rows_i]
            g2, rows_j_pos = _expand_ranges(k_offs[ks], k_counts[ks])
            rows_j = k_order[rows_j_pos]
            ja_b = l_i[rows_j]
            t_ij = l_t[rows_i[g2]] - l_t[rows_j]
            _, uniq = np.unique(_triplet_keys(ja_b, t_ij), return_index=True)
            ja_b, t_ij = ja_b[uniq], t_ij[uniq]
            grp, nu = _expand_ranges(offs[ja_b], n_orb_atom[ja_b])
            edge_mu.append(np.repeat(mu_loc[None, :], nu.size, axis=0).ravel())
            edge_nu.append(np.repeat(nu, n_mu))
            edge_t.append(np.repeat(t_ij[grp], n_mu, axis=0))
    e_mu = np.concatenate(edge_mu) if edge_mu else np.zeros(0, dtype=np.int64)
    e_nu = np.concatenate(edge_nu) if edge_nu else np.zeros(0, dtype=np.int64)
    e_t = np.concatenate(edge_t, axis=0) if edge_t else np.zeros((0, 3), dtype=np.int64)
    if extra_edges:
        x = np.asarray([(m, n, t[0], t[1], t[2]) for m, n, t in extra_edges], dtype=np.int64).reshape(-1, 5)
        e_mu = np.concatenate([e_mu, x[:, 0]])
        e_nu = np.concatenate([e_nu, x[:, 1]])
        e_t = np.concatenate([e_t, x[:, 2:5]], axis=0)
    a_mu = np.concatenate([e_mu, e_nu])
    a_nu = np.concatenate([e_nu, e_mu])
    t_half = int(max(np.max(np.abs(e_t)) if e_t.size else 0, np.max(np.abs(box_shifts)))) + 1
    t_stride = 2 * t_half + 1

    def _t_code(t: np.ndarray) -> np.ndarray:
        return ((t[:, 0] + t_half) * t_stride + (t[:, 1] + t_half)) * t_stride + (t[:, 2] + t_half)

    n_codes = t_stride**3
    e_code = _t_code(e_t)
    a_code = np.concatenate([e_code, 2 * t_half * (t_stride * t_stride + t_stride + 1) - e_code])
    used_codes = np.flatnonzero(np.bincount(a_code, minlength=n_codes))
    extra_codes = np.setdiff1d(used_codes, _t_code(box_shifts))
    if extra_codes.size:
        ex = np.stack([extra_codes // (t_stride * t_stride) - t_half, (extra_codes // t_stride) % t_stride - t_half,
                       extra_codes % t_stride - t_half], axis=1)  # fmt: skip
        ex_order = np.lexsort((ex[:, 2], ex[:, 1], ex[:, 0]))
        shifts_list.extend((int(r[0]), int(r[1]), int(r[2])) for r in ex[ex_order])
    shifts_np = np.asarray(shifts_list, dtype=np.int64)
    n_sh = len(shifts_list)
    code_to_idx = np.full(n_codes, -1, dtype=np.int64)
    code_to_idx[_t_code(shifts_np)] = np.arange(n_sh, dtype=np.int64)
    c_all = code_to_idx[a_code]
    keys = np.unique((a_mu * n_sh + c_all) * max(n_orb, 1) + a_nu)
    src = (keys // (n_sh * max(n_orb, 1))).astype(np.int32)
    eci = ((keys // max(n_orb, 1)) % n_sh).astype(np.int32)
    dst = (keys % max(n_orb, 1)).astype(np.int32)
    t_vecs = np.stack([cell @ np.asarray(t, dtype=np.float64) for t in shifts_list], axis=0)
    vec = (pos[orb_atom[dst]] + t_vecs[eci]) - pos[orb_atom[src]]
    neg_idx = code_to_idx[_t_code(-shifts_np)]
    t_keys = (dst.astype(np.int64) * n_sh + neg_idx[eci]) * max(n_orb, 1) + src
    row_ptr = np.zeros(n_orb + 1, dtype=np.int32)
    row_ptr[1:] = np.cumsum(np.bincount(src, minlength=n_orb))
    return {
        "nsc": np.asarray(nsc), "cell_shifts": shifts_np.astype(np.int32), "src_orb": src, "dst_unit_orb": dst,
        "edge_cell_idx": eci, "edge_vectors": vec, "row_ptr": row_ptr,
        "transpose_edge_idx": np.searchsorted(keys, t_keys).astype(np.int32),
    }  # fmt: skip


def _grid_plan_revision() -> int:
    """``jsiesta_grid_plan_revision()`` of the loaded library; 1 for libraries built before it existed."""
    lib = load_ffi_library()
    return int(lib.jsiesta_grid_plan_revision()) if hasattr(lib, "jsiesta_grid_plan_revision") else 1


needs_plan_revision_2 = pytest.mark.skipif(
    _grid_plan_revision() < 2,
    reason="library built before grid-plan revision 2 (owner-computes kernels, plan without per-entry records): "
    "rebuild the C++ library",
)

_SPECIES: dict[str, object] = {}


def _species(label: str):  # noqa: ANN202
    if label not in _SPECIES:
        _SPECIES[label] = PSMLBasisLoader().load_species(label, str(PSML_DIR / f"{label}.psml"))
    return _SPECIES[label]


def _structure(cell: np.ndarray, symbols: list[str], frac: np.ndarray, pbc=(True, True, True)) -> Structure:  # noqa: ANN001
    labels = tuple(dict.fromkeys(symbols))
    return Structure(
        cell=jnp.asarray(cell), positions=jnp.asarray(frac @ np.asarray(cell).T),
        species_indices=tuple(labels.index(s) for s in symbols), atomic_numbers=tuple(Z[s] for s in symbols),
        species_labels=labels, initial_moments=jnp.zeros((len(symbols), 3)), pbc=tuple(pbc),
    )  # fmt: skip


def _basis(structure: Structure):  # noqa: ANN202
    return PSMLBasisLoader().build_basis(structure, {lab: _species(lab) for lab in structure.species_labels})


def _assert_same_pattern(pattern, ref: dict[str, np.ndarray]) -> None:  # noqa: ANN001
    assert tuple(pattern.nsc) == tuple(int(x) for x in ref["nsc"])
    for field in ("cell_shifts", "src_orb", "dst_unit_orb", "edge_cell_idx", "edge_vectors", "row_ptr",
                  "transpose_edge_idx"):  # fmt: skip
        got = np.asarray(getattr(pattern, field))
        assert got.shape == ref[field].shape, field
        assert np.array_equal(got, ref[field]), field


def _cases() -> list[tuple[str, Structure, float]]:
    rng = np.random.default_rng(20261214)
    a = 5.13
    fcc = np.array([[0.0, a, a], [a, 0.0, a], [a, a, 0.0]])
    out = [
        ("si2_primitive_many_images", _structure(fcc, ["Si", "Si"], np.array([[0, 0, 0], [0.25, 0.25, 0.25]])), 1.0),
        ("si2_hfx_range", _structure(fcc, ["Si", "Si"], np.array([[0, 0, 0], [0.25, 0.25, 0.25]])), 1.3),
        ("h2o_molecule_no_pbc", _structure(np.eye(3) * 14.0, ["O", "H", "H"],
                                           np.array([[0.5, 0.5, 0.5], [0.555, 0.54, 0.5], [0.445, 0.54, 0.5]]),
                                           pbc=(False, False, False)), 1.0),  # fmt: skip
        ("slab_pbc_xy", _structure(np.diag([7.3, 7.3, 30.0]), ["Si", "O", "H"],
                                   np.array([[0.1, 0.2, 0.4], [0.6, 0.5, 0.45], [0.3, 0.9, 0.52]]),
                                   pbc=(True, True, False)), 1.0),  # fmt: skip
    ]
    for trial in range(8):
        n = int(rng.integers(1, 7))
        cell = np.diag(rng.uniform(5.0, 16.0, 3)) + rng.uniform(-4.0, 4.0, (3, 3))  # skewed, often smaller than 2 rc
        symbols = [str(s) for s in rng.choice(["Si", "O", "H"], n)]
        frac = rng.uniform(-0.3, 1.3, (n, 3))  # positions not wrapped into the cell
        pbc = (True, True, True) if trial % 3 == 0 else tuple(bool(x) for x in rng.integers(0, 2, 3))
        out.append((f"random{trial}", _structure(cell, symbols, frac, pbc), 1.0 + 0.25 * (trial % 2)))
    return out


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c[0])
def test_pattern_builder_matches_previous_algorithm(case) -> None:  # noqa: ANN001
    """Bitwise the same edges, shifts, edge vectors and transposes as the previous builder."""
    _, structure, scale = case
    basis = _basis(structure)
    pattern = build_sparse_pattern(structure, basis, orbital_range_scale=scale)
    _assert_same_pattern(pattern, _reference_pattern(structure, basis, orbital_range_scale=scale))
    # Hermitian closure: the transpose of the transpose is the edge, with the opposite shift
    tr = np.asarray(pattern.transpose_edge_idx)
    assert np.array_equal(tr[tr], np.arange(pattern.n_edges))
    sh = np.asarray(pattern.cell_shifts)[np.asarray(pattern.edge_cell_idx)]
    assert np.array_equal(sh[tr], -sh)


def test_pattern_builder_with_extra_edges_matches_previous_algorithm() -> None:
    a = 5.13
    st = _structure(np.array([[0.0, a, a], [a, 0.0, a], [a, a, 0.0]]), ["Si", "O"],
                    np.array([[0, 0, 0], [0.27, 0.24, 0.26]]))  # fmt: skip
    basis = _basis(st)
    extra = [(0, 1, (9, 0, -9)), (2, 0, (0, 0, 0)), (1, 3, (5, 4, 3))]
    _assert_same_pattern(build_sparse_pattern(st, basis, extra_edges=extra),
                         _reference_pattern(st, basis, extra_edges=extra))  # fmt: skip


def _si8(displacement: float = 0.0) -> tuple[Structure, object, object]:
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float64)
    frac = np.concatenate([base, base + 0.25])
    frac[0] += np.array([0.013, 0.004, -0.007]) + displacement
    st = _structure(np.eye(3) * 10.26, ["Si"] * 8, frac)
    basis = _basis(st)
    return st, basis, build_sparse_pattern(st, basis)


def _kernels(st, basis, pattern, mesh) -> dict[str, np.ndarray]:  # noqa: ANN001
    packed = _pack_basis_grid_buffers(basis, pattern)
    tc = TwoCenterEvaluator().evaluate(st, basis, pattern, SCFConfig(nspin=2))
    s = np.asarray(tc.overlap)
    dm = jnp.asarray(np.stack([0.11 * s, 0.07 * s * np.cos(np.arange(s.size))[np.asarray(pattern.transpose_edge_idx)]
                               + 0.07 * s * np.cos(np.arange(s.size))]))  # fmt: skip
    rho = rhoofd_differentiable(dm, st.positions, st.cell, packed, mesh, 2)
    v = jnp.cos(jnp.arange(rho.size, dtype=jnp.float64) * 1e-3).reshape(rho.shape)
    vm = vmat_differentiable(v, st.positions, st.cell, packed, pattern.n_edges, 2)
    _, pull = jax.vjp(lambda d, p, c: rhoofd_differentiable(d, p, c, packed, mesh, 2), dm, st.positions, st.cell)
    d_dm, d_pos, d_cell = pull(v)
    return {"rho": np.asarray(rho), "vmat": np.asarray(vm), "d_dm": np.asarray(d_dm), "d_pos": np.asarray(d_pos),
            "d_cell": np.asarray(d_cell)}  # fmt: skip


@needs_plan_revision_2
@pytest.mark.skipif(
    on_gpu(),
    reason="checks the bitwise determinism of the CPU OpenMP owner-computes kernels across OMP_NUM_THREADS; with a GPU "
    "default backend the CUDA kernels run instead (atomicAdd accumulation, no fixed summation order, no OpenMP threads)",
)
def test_mesh_kernels_do_not_depend_on_the_thread_count() -> None:
    """rhoofd, vmat and the DM part of dfscf are bitwise equal for 1, 2, 3 and 8 threads (owner-computes)."""
    st, basis, pattern = _si8(0.001)
    mesh = choose_mesh_dimensions(st.cell, 60.0)
    old = os.environ.get("OMP_NUM_THREADS")
    try:
        res = {}
        for nt in (1, 2, 3, 8):
            os.environ["OMP_NUM_THREADS"] = str(nt)  # read by the kernels at every call
            res[nt] = _kernels(st, basis, pattern, mesh)
    finally:
        if old is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = old
    for nt in (2, 3, 8):
        for key in ("rho", "vmat", "d_dm"):
            assert np.array_equal(res[nt][key], res[1][key]), (nt, key)
        # position and cell gradients are summed per thread: equal to rounding
        for key in ("d_pos", "d_cell"):
            np.testing.assert_allclose(res[nt][key], res[1][key], rtol=1e-12, atol=1e-13 * np.max(np.abs(res[1][key])))


_SUBPROCESS = """
import os, sys, numpy as np
sys.path.insert(0, {tests!r})
import test_setup_scaling as t
from jax_siesta.grid import choose_mesh_dimensions
st, basis, pattern = t._si8(0.002)
res = t._kernels(st, basis, pattern, choose_mesh_dimensions(st.cell, 60.0))
np.savez({out!r}, **res)
"""


def _kernels_in_subprocess(tmp_path: Path, env: dict[str, str]) -> dict[str, np.ndarray]:
    out = tmp_path / "res.npz"
    code = _SUBPROCESS.format(tests=str(Path(__file__).resolve().parent), out=str(out))
    # Allocate device memory on demand: the parent test process may already hold a preallocated XLA pool on the GPU
    # (A100 job 30625541: the subprocesses ran out of device memory without this); no effect on the CPU.
    full_env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false", **env}
    subprocess.run([sys.executable, "-c", code], check=True, env=full_env, timeout=600)
    with np.load(out) as f:
        return {k: f[k] for k in f.files}


@needs_plan_revision_2
def test_hashed_block_table_and_generic_plan_agree_with_the_atom_block_plan(tmp_path: Path) -> None:
    """The plan representations against each other on the same system: the hashed atom-pair table (forced with
    ``JSIESTA_GRID_DENSE_BLOCK_LIMIT=0``) is bitwise the dense one; the generic per-orbital path (per-entry records
    and edge lookups, ``JSIESTA_GRID_FORCE_GENERIC=1``) sums in another order and agrees to rounding."""
    ref = _kernels_in_subprocess(tmp_path, {"JSIESTA_GRID_DENSE_BLOCK_LIMIT": "64000000"})
    hashed = _kernels_in_subprocess(tmp_path, {"JSIESTA_GRID_DENSE_BLOCK_LIMIT": "0"})
    generic = _kernels_in_subprocess(tmp_path, {"JSIESTA_GRID_FORCE_GENERIC": "1"})
    for key in ref:
        scale = np.max(np.abs(ref[key]))
        # Bitwise on the CPU. On the GPU a hashed table makes the CUDA plan fall back to its per-edge kernel, another
        # summation order (with atomics), so the two agree to rounding only: the same bound as the generic path below.
        # The A100 run (reports/perf/job30625541) failed on rho without printing the size of the difference; whole
        # runs there, GPU hashed against GPU dense, differed by 1.1e-13 eV and 1.3e-12 eV/Ang (H2O).
        assert_bitwise_on_cpu(hashed[key], ref[key], gpu_atol=1e-10 * scale, err_msg=key)
        # summation order differs; the cell gradient sums terms much larger than itself (5.8e-12 of the largest
        # element seen for Si8)
        np.testing.assert_allclose(generic[key], ref[key], rtol=0, atol=1e-10 * scale, err_msg=key)


def _status_mib(field: str) -> float:
    m = re.search(rf"^{field}:\s+(\d+)\s+kB", Path("/proc/self/status").read_text(), flags=re.M)
    assert m is not None
    return int(m.group(1)) / 1024.0


_PEAK_SUBPROCESS = """
import json, sys
from pathlib import Path
sys.path.insert(0, {tests!r})
import jax, jax.numpy as jnp
import test_setup_scaling as t
from jax_siesta.grid import choose_mesh_dimensions
st, basis, pattern = t._si8(0.0037)
mesh = choose_mesh_dimensions(st.cell, 100.0)
packed = t._pack_basis_grid_buffers(basis, pattern)
dm = jnp.ones((1, pattern.n_edges)) * 1e-3
jax.block_until_ready(t.rhoofd_differentiable(dm, st.positions, st.cell, packed, mesh, 1))
moved = st.positions + 1e-6
jax.block_until_ready(moved)
rss0 = t._status_mib("VmRSS")
Path("/proc/self/clear_refs").write_text("5")
jax.block_until_ready(t.rhoofd_differentiable(dm, moved, st.cell, packed, mesh, 1))
print(json.dumps({{"peak": t._status_mib("VmHWM") - rss0, "kept": t._status_mib("VmRSS") - rss0}}))
"""


@needs_plan_revision_2
@pytest.mark.skipif(not Path("/proc/self/clear_refs").exists(), reason="needs Linux /proc to reset the peak")
def test_grid_plan_build_peak_memory_is_bounded_by_the_plan() -> None:
    """The peak resident memory of a plan build is at most twice what the plan keeps, plus 64 MiB.

    Robustness: a first call on the same shapes compiles the call; the measured call then uses positions moved by
    1e-6 Bohr (same pattern and shapes), so its plan is built inside the measured window and nothing is compiled. The
    peak (``VmHWM``) is reset just before that call; the kept size is the resident growth over the call. The bound has
    a factor 2 and an absolute margin against allocator noise; the previous build (per-entry records of 112 bytes per
    orbital value next to the plan) peaked at 7 to 8 times the kept plan and fails it.
    """
    # Measured in a new process: in a process that has run other tests the allocator hands the plan memory that was
    # freed before, the resident size then does not grow and nothing is measured (seen in a full run with jax 0.12.1:
    # kept 0.5 MiB).
    code = _PEAK_SUBPROCESS.format(tests=str(Path(__file__).resolve().parent))
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    out = subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=600, capture_output=True, text=True)
    res = json.loads(out.stdout.strip().splitlines()[-1])
    peak, kept = res["peak"], res["kept"]
    assert kept > 5.0, kept  # the plan was built here
    assert peak <= 2.0 * kept + 64.0, (peak, kept)
