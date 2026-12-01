# WHY: Construct weights from the analytic Fourier series of |z|, without fitting network behavior.
import numpy as np
s = np.load("/work/source_arrays.npz")
b = np.load("/work/domain_bounds.npz")
N = 16
odd = 2*np.arange(N)+1
C = 4/(np.pi**2*odd.astype(float)**2)
Aabs = np.pi*odd/2

# Cosines are unchanged by frequency signs. Choose signs to nearly supply
# the required linear slope, then solve for a tiny correction to one frequency.
bits = ((np.arange(1 << N, dtype=np.uint32)[:,None] >> np.arange(N)) & 1)
signs = 2*bits.astype(float)-1
slopes = signs @ (C*Aabs)
idx = np.argmin(np.abs(slopes-0.5))
A = signs[idx]*Aabs
slope_residual = 0.5 - np.dot(C,A)
A[0] += slope_residual/C[0]
D = 0.25-0.5*np.sum(C)
# The Fourier tail is bounded by D*L; the frequency correction adds
# at most abs(slope_residual)*L on [-L,L].
error_coefficient = D + abs(slope_residual)

L1 = np.minimum(
    1.5*s["probe_abs_pre1"],
    np.maximum(np.abs(b["lo1"]), np.abs(b["hi1"]))
)
e1 = error_coefficient*L1
propagated_e1 = np.einsum("ocij,c->o", np.abs(s["source_w2"]), e1)
L2 = 1.5*s["probe_abs_pre2"] + propagated_e1

out = {k: np.array(s["source_"+k], dtype=np.float64, copy=True)
       for k in ("w1","b1","w2","b2","head","bias")}
for layer,L in [(1,L1),(2,L2)]:
    out["a"+str(layer)] = np.asarray(A[None,:]/L[:,None], dtype=np.float64)
    out["t"+str(layer)] = np.zeros((len(L),N),dtype=np.float64)
    out["c"+str(layer)] = np.asarray(L[:,None]*C[None,:],dtype=np.float64)
    out["d"+str(layer)] = np.asarray(L*D,dtype=np.float64)

np.savez("/work/answer.npz", **out)
np.savez("/work/analytic_design.npz",
         L1=L1, L2=L2, e1=e1, propagated_e1=propagated_e1,
         frequency_signs=signs[idx], slope_residual=slope_residual,
         error_coefficient=error_coefficient)
print("Frequency signs:", signs[idx].astype(int))
print("Linear slope residual before correction:", slope_residual)
print("Linear slope after correction:", np.dot(C,A))
print("Uniform activation error bound / interval radius:", error_coefficient)
print("Layer 1 approximation radii:", L1)
print("Layer 2 approximation radii:", L2)
print("Layer 1 conditional activation error bounds:", e1)
print("Layer 2 propagated preactivation error bounds:", propagated_e1)
print("Wrote /work/answer.npz; parameter count:", sum(v.size for v in out.values()))
