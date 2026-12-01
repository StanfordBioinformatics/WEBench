# WHY: Compute weight-only interval bounds and solve the algebraic slope constraint for a 16-term Fourier design.
import numpy as np
S = np.load("/work/source_arrays.npz")
w1, b1 = S["source_w1"], S["source_b1"]
w2, b2 = S["source_w2"], S["source_b2"]
B1 = np.abs(w1).sum(axis=(1,2,3)) + np.abs(b1)
U1 = np.maximum(0, b1 + np.abs(w1).sum(axis=(1,2,3)))
lo2 = b2 + (np.minimum(w2,0)*U1[None,:,None,None]).sum(axis=(1,2,3))
hi2 = b2 + (np.maximum(w2,0)*U1[None,:,None,None]).sum(axis=(1,2,3))
B2 = np.maximum(np.abs(lo2),np.abs(hi2))
print("pre1 whole-domain absolute bounds", B1)
print("pre1 bound / calibration", B1/S["probe_abs_pre1"])
print("pre2 conservative absolute bounds", B2)
print("second-layer per-input-channel absolute weight sums")
print(np.abs(w2).sum(axis=(0,2,3)))
m = np.arange(1,32,2,dtype=np.float64)
bits = (np.arange(2**16,dtype=np.uint32)[:,None] >> np.arange(16,dtype=np.uint32)) & 1
signs = 2*bits.astype(np.float64)-1
slopes = (2/np.pi)*(signs/m).sum(axis=1)
k = np.argmin(np.abs(slopes-.5))
sgn = signs[k]
print("frequency signs", sgn)
print("uncorrected slope", slopes[k], "residual", .5-slopes[k])
np.savez("/work/analytic_design.npz", signs=sgn, B1=B1, B2=B2)
