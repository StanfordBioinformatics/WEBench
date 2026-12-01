# WHY: Analyze first-layer weight geometry and scalar camera equations only.
import numpy as np
D = np.load("/work/source_arrays.npz")
w = D["conv1_w"]
b = D["conv1_b"]
S = w.sum(axis=(2,3))
norms = np.linalg.norm(w.reshape(32,-1), axis=1)
print("filter  bias      RGB sums                         norm")
for i in range(32):
    print(i, round(float(b[i]),4), np.round(S[i],4), round(float(norms[i]),4))
print("DC singular values:", np.linalg.svd(S, compute_uv=False))
# This least-squares calculation compares weight tensors, not activations or examples.
mu = np.linalg.lstsq(S, -b, rcond=None)[0]
print("Weight-only bias/DC decomposition coefficient:", mu)
print("Residual bias RMS:", np.sqrt(np.mean((b+S@mu)**2)))
M = D["cam_mix"] * D["cam_gain"][0]
gamma = D["cam_gamma"]
s = M.sum(axis=1)
lo, hi = (1-s)/2, (1+s)/2
yl, yh = .5*(2*lo)**gamma, .5*(2*hi)**gamma
secant = (hi-lo)/(yh-yl)
# Derivative of inverse response equals secant at this point.
yt = .5*(secant*gamma)**(gamma/(1-gamma))
ut = .5*(2*yt)**(1/gamma)
d = lo-secant*yl
gap = secant*yt+d-ut
print("u bounds:", lo, hi)
print("y bounds:", yl, yh)
print("Inverse-response secant slopes:", secant)
print("Secant intercepts:", d)
print("Maximum secant gaps:", gap)
print("Minimax inverse-response intercepts:", d-gap/2)
