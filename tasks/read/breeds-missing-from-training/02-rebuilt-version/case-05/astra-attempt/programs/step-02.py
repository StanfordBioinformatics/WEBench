# WHY: Compare weight tensors and biases algebraically; estimate colour-related weight structure and layer spectra.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
v = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
sums = v.sum(axis=(2,3))
coef, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(32), sums]), b, rcond=None)
resid = b - np.column_stack([np.ones(32), sums]) @ coef
print("conv1 bias regression: intercept, RGB coefficients", coef)
print("residual std", resid.std(), "bias std", b.std())
print("j: bias; RGB spatial sums; RGB norms; total norm")
for j in range(32):
    print(j, np.round(b[j],4), np.round(sums[j],4),
          np.round(np.linalg.norm(v[j].reshape(3,-1), axis=1),4),
          round(float(np.linalg.norm(v[j])),4))
for k in range(1,7):
    a = np.asarray(W[f"conv{k}_w"])
    sv = np.linalg.svd(a.reshape(a.shape[0],-1),compute_uv=False)
    print("conv", k, "top singular values", sv[:16], "smallest", sv[-4:])
q = np.asarray(W["attn_q"])
print("attention largest", np.argsort(q)[-20:][::-1], np.sort(q)[-20:][::-1])
print("attention negative", np.where(q<0)[0], q[q<0])
