"""Compare the local potential and the projector energies of a PseudoDojo psp8 file with its PSML twin."""
import sys
import numpy as np
import xml.etree.ElementTree as ET
from scipy.interpolate import CubicSpline
d, el = sys.argv[1], sys.argv[2]
lines = open(f"{d}/{el}.psp8").read().replace("D", "E").splitlines()
mmax = int(lines[2].split()[4])
lloc = int(lines[2].split()[3])
i0 = next(i for i, s in enumerate(lines[6:], 6) if s.split() == [str(lloc)])
tab = np.array([[float(x) for x in s.split()] for s in lines[i0 + 1:i0 + 1 + mmax]])
r8, v8 = tab[:, 1], tab[:, 2]
ekb8 = [[float(x) for x in s.split()[1:]] for s in lines[6:i0] if len(s.split()) == 3 and "." in s.split()[1] and s.split()[0].isdigit() and len(s.split()[0]) == 1]
root = ET.parse(f"{d}/{el}.psml").getroot()
for e in root.iter():
    e.tag = e.tag.split("}")[-1]
grid = np.array(root.find("grid").find("grid-data").text.split(), float)
loc = root.find("local-potential")
g = loc.find("grid")
gl = np.array(g.find("grid-data").text.split(), float) if g is not None else grid
vl = np.array(loc.find("radfunc").find("data").text.split(), float)
gl = gl[: len(vl)]
m = (r8 > 0.02) & (r8 < min(gl[-1], 5.0))
diff = CubicSpline(gl, vl)(r8[m]) - v8[m]
print(el, "local potential: max |psml - psp8| =", np.abs(diff).max(), "Ha on", m.sum(), "points; scale", np.abs(v8[m]).max())
ek = sorted(float(p.get("ekb")) for p in root.iter("proj"))
print(el, "ekb psml:", np.round(ek, 6))
print(el, "ekb psp8:", np.round(sorted(x for row in ekb8 for x in row), 6))
