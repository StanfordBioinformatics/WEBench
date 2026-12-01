# WHY: Analyze the known inverse-camera equations and first-layer weight tensors only.
import numpy as np
z = np.load("/work/supplied.npz")
A = z["cam_gain"][0] * z["cam_mix"]
gamma = z["cam_gamma"]
r = 1/gamma
d = A.sum(axis=1)
lo = 2*((1-d)**gamma-1)
hi = 2*((1+d)**gamma-1)
# Standardised pre-gamma value F(t) = 2*((1+t/2)**r-1).
F = lambda t: 2*((1+t/2)**r-1)
s = (F(hi)-F(lo))/(hi-lo)
tangent_point = 2*((s/r)**(1/(r-1))-1)
chord_b = F(lo)-s*lo
chord_gap = s*tangent_point+chord_b-F(tangent_point)
b = chord_b-chord_gap/2
print("A:\n", A, "\nA inverse:\n", np.linalg.inv(A))
print("Standardised camera interval:", lo, hi)
print("Mid-grey inverse slopes:", r)
print("Minimax inverse slopes:", s)
print("Minimax inverse offsets:", b)
print("Uniform scalar error bounds:", chord_gap/2)
print("RGB standardised error bounds:", np.abs(np.linalg.inv(A)) @ (chord_gap/2))
w = z["conv1_w"]
sums = w.sum(axis=(2,3))
norms = np.linalg.norm(w.reshape(32,-1), axis=1)
dc_fraction = np.linalg.norm(sums,axis=1)/(np.sqrt(15)*norms)
print("Conv1 channel: norm, RGB sums, bias, constant-subspace norm fraction")
for i in range(32):
    print(i, np.round(norms[i],4), np.round(sums[i],4),
          round(float(z["conv1_b"][i]),4), round(float(dc_fraction[i]),4))
print("Conv1 matrix singular values:", np.linalg.svd(w.reshape(32,-1),compute_uv=False))
np.savez("/work/camera_analysis.npz", A=A, slopes=s, offsets=b,
         lower=lo, upper=hi, error_bounds=chord_gap/2)
