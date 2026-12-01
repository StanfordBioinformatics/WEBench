# WHY: Compare first-layer biases with weight-derived colour directions, and inspect
# channel spectra. These are calculations on supplied tensors, not network evaluations.
import numpy as np
from scipy.optimize import least_squares
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
dc = w.sum(axis=(2,3))
norm = np.linalg.norm(w.reshape(32,-1),axis=1)
A = np.column_stack([dc, np.ones(32)])
coef, *_ = np.linalg.lstsq(A, b, rcond=None)
res = b - A@coef
print("Bias versus RGB DC sums: coefficients", coef)
print("R-squared", 1-np.sum(res**2)/np.sum((b-b.mean())**2))
print("Weight-normalised robust coefficients",
      least_squares(lambda c: (A@c-b)/norm, coef, loss="soft_l1", f_scale=.05).x)
print("First layer: index, RGB DC sums, norm, bias")
for i in range(32):
    print(i, np.round(dc[i],4), round(norm[i],4), round(b[i],4))
for l in range(1,7):
    a = np.asarray(W[f"conv{l}_w"])
    sv = np.linalg.svd(a.reshape(a.shape[0],-1),compute_uv=False)
    p = sv**2/np.sum(sv**2)
    print("Layer", l, "top singular values", np.round(sv[:12],4),
          "effective rank", round(float(np.exp(-np.sum(p*np.log(p)))),2))
q = np.asarray(W["attn_q"])
print("Attention largest:", [(int(i),round(float(q[i]),5)) for i in np.argsort(q)[-16:][::-1]])
print("Attention smallest:", [(int(i),round(float(q[i]),5)) for i in np.argsort(q)[:12]])
