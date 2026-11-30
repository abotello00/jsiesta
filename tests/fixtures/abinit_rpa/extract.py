"""Collect the ABINIT silicon RPA reference into ``si_rpa_reference.npz`` (run from the directory with si_k4, si_k6)."""

import re
import sys

import netCDF4
import numpy as np

N_G = 15  # G = 0 and the 14 shortest reciprocal vectors (the (111) and (200) stars)
out: dict[str, np.ndarray] = {}
for k in (4, 6):
    run = f"{sys.argv[1]}/si_k{k}"
    text = open(f"{run}/si.abo").read()
    eps = np.array(re.findall(r"dielectric constant =\s+([\d.]+)", text), float)
    eps_nlf = np.array(re.findall(r"dielectric constant without local fields =\s+([\d.]+)", text), float)
    # Data sets 3 to 6: (bands, cut-off of the dielectric matrix in Ha) = (30, 6), (60, 6), (150, 6), (150, 10).
    out[f"k{k}_eps_macro"] = eps
    out[f"k{k}_eps_macro_no_local_fields"] = eps_nlf
    d = netCDF4.Dataset(f"{run}/scro_SCR.nc")
    em1 = np.asarray(d["inverse_dielectric_function"][:, 0, 0, 0, :N_G, :N_G, :])
    out[f"k{k}_q"] = np.asarray(d["qpoints_dielectric_function"][:])
    out[f"k{k}_g"] = np.asarray(d["reduced_coordinates_plane_waves_dielectric_function"][0, :N_G, :])  # stored once
    out[f"k{k}_epsm1"] = em1[..., 0] + 1j * em1[..., 1]
    out[f"k{k}_kpoints"] = np.asarray(d["reduced_coordinates_of_kpoints"][:])
    out[f"k{k}_eigenvalues_ha"] = np.asarray(d["eigenvalues"][0, :, :12])
    out[f"k{k}_q_gamma_limit"] = np.asarray(d["qpoints_gamma_limit"][:])
    assert float(np.asarray(d["frequencies_dielectric_function"][0]).max()) == 0.0
np.savez_compressed("si_rpa_reference.npz", **out)
for name, value in out.items():
    print(name, value.shape)
