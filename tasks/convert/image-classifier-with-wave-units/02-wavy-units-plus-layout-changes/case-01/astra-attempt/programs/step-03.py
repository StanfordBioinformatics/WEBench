# WHY: Derive Fourier-mixture coefficients and whole-input-domain affine bounds from weights only.
import numpy as np
from itertools import product
p = np.load("/work/source_packet.npz")
n = np.arange(1, 16, 2, dtype=np.float64)
base_c = 4 / (np.pi**2 * n**2)
choices = []
for s in product((-1., 1.), repeat=8):
    a = np.asarray(s) * n * np.pi / 2
    delta = (0.5 - np.dot(base_c, a)) / a[-1]
    choices.append((abs(delta), s, delta))
_, signs, delta = min(choices)
a = np.asarray(signs) * n * np.pi / 2
c = base_c.copy()
c[-1] += delta
d = 0.25 - 0.5*c.sum()
tail = 0.25 - (2/np.pi**2)*np.sum(1/n**2)
print("Frequency signs:", signs)
print("Coefficient repair:", delta)
print("Normalized a:", a)
print("Normalized c:", c)
print("Normalized d:", d, "linear slope:", np.dot(a,c))
print("Uniform scalar error bound / radius:", tail + 0.5*abs(delta))
r1_domain = np.abs(p["source_b1"]) + np.abs(p["source_w1"]).sum(axis=(1,2,3))
print("Conv1 domain absolute bounds:", r1_domain)
print("Calibration/domain ratios:", p["probe_abs_pre1"]/r1_domain)
print("Conv2 absolute row sums:", np.abs(p["source_w2"]).sum(axis=(1,2,3)))
np.savez("/work/scalar_design.npz", a=a, c=c, d=d, error=tail+0.5*abs(delta))
