# WHY: Analyze only the camera equations and weight sums; no network is evaluated.
import numpy as np
from scipy.optimize import brentq
d = np.load("/work/source_arrays.npz")
A = float(d["cam_gain"][0]) * d["cam_mix"]
r = A.sum(axis=1)
gam = d["cam_gamma"]
lo = 2*((1-r)**gam-1)
hi = 2*((1+r)**gam-1)
slope = 4*r/(hi-lo)
# In standardized coordinates inverse response is F(t)=2*((1+t/2)**(1/gamma)-1).
# The best uniform affine approximation is the secant shifted down by half its largest gap.
tstar = 2*((gam*slope)**(gam/(1-gam))-1)
F = lambda t: 2*((1+t/2)**(1/gam)-1)
sec_intercept = -2*r - slope*lo
gap = slope*tstar + sec_intercept-F(tstar)
offset = sec_intercept-gap/2
print("camera standardized intervals", np.stack((lo,hi),axis=1))
print("minimax inverse slopes", slope)
print("minimax inverse offsets", offset)
print("inverse response uniform error bounds", gap/2)
print("source standardized color offset", np.linalg.solve(A, offset))
print("source standardized per-channel absolute-error bounds",
      np.abs(np.linalg.inv(A)) @ (gap/2))
ww = d["conv1_w"]
s = ww.sum(axis=(2,3))
print("conv1 per-filter [RGB weight sums, bias, norm]")
print(np.column_stack((s,d["conv1_b"], np.linalg.norm(ww.reshape(32,-1),axis=1))))
print("first-layer bias corrections", s @ np.linalg.solve(A,offset))
np.savez("/work/inverse_analysis.npz", A=A, lo=lo, hi=hi, slope=slope,
         offset=offset, response_error=gap/2)
