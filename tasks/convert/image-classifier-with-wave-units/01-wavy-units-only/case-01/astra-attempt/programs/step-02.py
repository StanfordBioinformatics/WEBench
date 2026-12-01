# WHY: Compute weight-only interval bounds and analytic Fourier error bounds; no network is evaluated.
import numpy as np
s = np.load("/work/source_arrays.npz")
w1, b1 = s["source_w1"], s["source_b1"]
w2, b2 = s["source_w2"], s["source_b2"]
r1 = np.abs(w1).sum((1,2,3))
lo1, hi1 = b1-r1, b1+r1
h1max = np.maximum(hi1, 0)
lo2 = b2 + (np.minimum(w2,0)*h1max[None,:,None,None]).sum((1,2,3))
hi2 = b2 + (np.maximum(w2,0)*h1max[None,:,None,None]).sum((1,2,3))
print("Layer 1 whole-domain lower/upper:", lo1, hi1)
print("Layer 1 bound / calibration:", (r1+abs(b1))/s["probe_abs_pre1"])
print("Layer 2 interval lower/upper:", lo2, hi2)
print("Layer 2 conv L1 rows:", np.abs(w2).sum((1,2,3)))
print("Layer 2 conv L2 rows:", np.sqrt((w2*w2).sum((1,2,3))))
N=15
odds=2*np.arange(N)+1
max_error_per_L = .25 - 2/np.pi**2*np.sum(1/odds**2)
squared_error_per_L2 = 2/np.pi**4*(np.pi**4/96-np.sum(1/odds**4))
print("15-mode Fourier uniform error / L:", max_error_per_L)
print("15-mode Fourier interval RMS error / L:", np.sqrt(squared_error_per_L2))
np.savez("/work/domain_bounds.npz", lo1=lo1, hi1=hi1, lo2=lo2, hi2=hi2)
