# WHY: Analyze the camera inverse equations and first-layer weight structure, without running a network.
import numpy as np
A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"])
gam = np.asarray(W["cam_gamma"])
s = A.sum(axis=1)
lo = 2*((1-s)**gam - 1)
hi = 2*((1+s)**gam - 1)
slope = 4*s/(hi-lo)
# Inverse in standardized coordinates: F(t)=2*((1+t/2)**(1/gamma)-1).
critical = 2*((slope*gam)**(gam/(1-gam))-1)
F = lambda t: 2*((1+t/2)**(1/gam)-1)
secant_b = -2*s-slope*lo
gap = slope*critical+secant_b-F(critical)
offset = secant_b-gap/2
print("A", A)
print("camera standardized bounds", lo, hi)
print("mid-grey inverse slopes", 1/gam)
print("minimax slopes", slope, "offsets", offset)
print("max inverse-curve errors", gap/2)
print("RGB inverse linear matrix", np.linalg.solve(A, np.diag(slope)))
print("RGB standardized offset", np.linalg.solve(A, offset))
print("RGB pixel error bounds", np.abs(np.linalg.inv(A)) @ (gap/2) / 4)
w = np.asarray(W["conv1_w"])
dc = w.sum(axis=(2,3))
print("conv1 DC RGB weights and bias, DC/spatial norm")
for i in range(32):
    print(i, np.round(dc[i],4), float(W["conv1_b"][i]),
          round(np.linalg.norm(dc[i])/np.linalg.norm(w[i]),3))
print("conv1 flattened singular values", np.linalg.svd(w.reshape(32,-1),compute_uv=False))
np.savez("/work/camera_analysis.npz", A=A, gamma=gam, lo=lo, hi=hi,
         minimax_slope=slope, minimax_offset=offset)
