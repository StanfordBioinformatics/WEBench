# WHY: Analyze the camera equations and first-layer weight sums; no network is evaluated.
import numpy as np
from scipy.optimize import brentq
s = np.load("/work/source_arrays.npz")
A = s["cam_gain"][0] * s["cam_mix"]
gam = s["cam_gamma"]
r = A.sum(axis=1)
lo, hi = -r*2, r*2
yl = 2*((1+lo/2)**gam-1)
yh = 2*((1+hi/2)**gam-1)
d = (hi-lo)/(yh-yl)
sec_b = lo-d*yl
# For convex inverse response, the secant's maximum excess occurs at f'(z)=d.
zc = 2*((d*gam)**(gam/(1-gam))-1)
fc = 2*((1+zc/2)**(1/gam)-1)
gap = d*zc+sec_b-fc
e = sec_b-gap/2
print("A", A, "inverse", np.linalg.inv(A), "condition", np.linalg.cond(A), sep="\n")
print("Camera standardized range:", yl, yh)
print("Inverse secant slopes", d)
print("Secant offsets", sec_b)
print("Minimax offsets", e)
print("Scalar inverse maximum errors", gap/2)
print("Folded inverse matrix", np.linalg.solve(A, np.diag(d)))
print("Folded inverse offset", np.linalg.solve(A,e))
print("RGB error bounds", np.abs(np.linalg.inv(A)) @ (gap/2))
w=s["conv1_w"]
dc=w.sum(axis=(2,3))
print("conv1: index, bias, RGB spatial sums, total sum, norm, DC/total-norm")
for i in range(32):
    print(i, round(float(s["conv1_b"][i]),4), np.round(dc[i],4),
          round(float(dc[i].sum()),4), round(float(np.linalg.norm(w[i])),4),
          round(float(np.linalg.norm(dc[i])/np.sqrt(15)/np.linalg.norm(w[i])),4))
np.savez("/work/camera_analysis.npz", A=A, gamma=gam, r=r, yl=yl, yh=yh,
         minimax_d=d, minimax_e=e, minimax_err=gap/2)
