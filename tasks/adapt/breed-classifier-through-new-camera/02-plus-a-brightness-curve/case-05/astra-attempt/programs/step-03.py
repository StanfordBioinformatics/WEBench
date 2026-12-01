# WHY: Analyze affine inverse-camera formulas over the complete pixel domain, plus first-layer weight statistics; no network is evaluated.
import numpy as np
from scipy.optimize import brentq
d = np.load("/work/source_arrays.npz")
A = d["cam_gain"][0] * d["cam_mix"]
gam = d["cam_gamma"]
s = A.sum(axis=1)
lo = 2*((1-s)**gam-1)
hi = 2*((1+s)**gam-1)
slope = 4*s/(hi-lo)
sec_b = -2*s - slope*lo
# The inverse is convex. Its largest secant gap occurs where its derivative equals the secant slope.
tstar = 2*((slope*gam)**(gam/(1-gam))-1)
invstar = 2*((1+tstar/2)**(1/gam)-1)
gap = slope*tstar + sec_b - invstar
b = sec_b-gap/2
print("A:", A)
print("A inverse:", np.linalg.inv(A))
print("Row sums:", s)
print("Standardized camera-channel domains:", np.stack([lo,hi],axis=1))
print("Mid-grey inverse slope:", 1/gam)
print("Minimax inverse slopes:", slope)
print("Minimax inverse intercepts:", b)
print("Max channel approximation errors:", gap/2)
print("Implied standardized RGB offset:", np.linalg.solve(A,b))
print("RGB component error bound:", np.abs(np.linalg.inv(A))@(gap/2))
w = d["conv1_w"]
spatial_sum = w.sum(axis=(2,3))
dc = spatial_sum.sum(axis=1)
print("conv1 DC response / bias / norm per filter:")
print(np.stack([dc,d["conv1_b"],np.sqrt((w*w).sum(axis=(1,2,3)))],axis=1))
print("First-layer channel-sum norms:", np.linalg.norm(spatial_sum,axis=0))
print("Channel spatial-sum RMS:", np.sqrt(np.mean(spatial_sum**2,axis=0)))
print("Condition number A:", np.linalg.cond(A))
np.savez("/work/camera_analysis.npz", A=A, gamma=gam, row_sums=s, lo=lo, hi=hi,
         slope=slope, intercept=b, error=gap/2)
