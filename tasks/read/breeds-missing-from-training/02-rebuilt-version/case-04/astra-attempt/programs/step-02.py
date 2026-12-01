# WHY: Measure first-layer color directions and a weight/bias least-squares relation; no inputs or activations are used.
import numpy as np
from scipy.linalg import lstsq
A = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
dc = A.sum(axis=(2,3))
norm = np.linalg.norm(A.reshape(32,-1), axis=1)
mu, _, _, _ = lstsq(dc / norm[:,None], -b / norm)
res = b + dc @ mu
print("Weight/bias least-squares color offset:", mu)
print("Corresponding pixel-scale offset:", 0.5 + 0.25*mu)
print("Relative residual:", np.linalg.norm(res/norm) / np.linalg.norm(b/norm))
print("channel  norm   bias      RGB DC                 DC-energy fraction")
for i in range(32):
    frac = np.sum(dc[i]**2)/(15*norm[i]**2)
    print(f"{i:2d} {norm[i]:6.3f} {b[i]:7.3f}  "
          f"{dc[i,0]:7.3f} {dc[i,1]:7.3f} {dc[i,2]:7.3f}   {frac:.3f}")
u,s,vh = np.linalg.svd(A.reshape(32,-1), full_matrices=False)
print("conv1 singular values:", np.round(s,3))
print("RGB weight covariance:\n", np.einsum("ocij,odij->cd", A,A))
print("DC weight covariance:\n", dc.T@dc)
np.savez("/work/first_layer_stats.npz", dc=dc, norm=norm, color_offset=mu, residual=res)
