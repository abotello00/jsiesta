"""Collect the ABINIT silicon RPA screening at imaginary frequencies into ``si_rpa_imfreq_reference.npz``.

usage: python extract_imfreq.py <directory with the output of scr_k4_imfreq.abi>
"""

import glob
import sys

import netCDF4
import numpy as np

N_G = 15  # G = 0 and the 14 shortest reciprocal vectors (the (111) and (200) stars)
d = netCDF4.Dataset(glob.glob(f"{sys.argv[1]}/*SCR.nc")[0])
em1 = np.asarray(d["inverse_dielectric_function"][:, :, 0, 0, :N_G, :N_G, :])
frequencies = np.asarray(d["frequencies_dielectric_function"][:])
assert np.abs(frequencies[:, 0]).max() == 0.0  # purely imaginary
out = {
    "k4_frequencies_ha": frequencies[:, 1],
    "k4_q": np.asarray(d["qpoints_dielectric_function"][:]),
    "k4_g": np.asarray(d["reduced_coordinates_plane_waves_dielectric_function"][0, :N_G, :]),
    "k4_epsm1": em1[..., 0] + 1j * em1[..., 1],  # [q, frequency, G, G']
    "k4_q_gamma_limit": np.asarray(d["qpoints_gamma_limit"][:]),
}
np.savez_compressed("si_rpa_imfreq_reference.npz", **out)
for name, value in out.items():
    print(name, value.shape)
