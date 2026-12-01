# WHY: Analyze first-layer weight structure and folded-bias statistics, using no inputs or network evaluations.
import numpy as np
D = np.load("/work/weight_copy.npz")
w, b = D["conv1_w"], D["conv1_b"]
sums = w.sum(axis=(2,3))
norms = np.linalg.norm(w.reshape(32,-1), axis=1)
print("RGB coefficient second moment:\n", np.einsum("ocxy,odxy->cd", w, w))
print("RGB spatial-sum second moment:\n", sums.T @ sums)
print("filter | norm | bias | spatial sums R G B | leading RGB axis | separability")
for i in range(32):
    u, s, vt = np.linalg.svd(w[i].reshape(3,15), full_matrices=False)
    col = u[:,0]
    if col.sum() < 0:
        col = -col
    print(i, round(norms[i],3), round(b[i],3),
          np.round(sums[i],3), np.round(col,3),
          round(float(s[0]**2 / (s@s)),3))
# This is a weight-to-weight least-squares diagnostic, not a fit to activations.
mu, _, _, _ = np.linalg.lstsq(sums, -b, rcond=None)
res = b + sums @ mu
print("Bias-cancellation RGB vector (not a reliable image-mean estimate):", mu)
print("bias residual RMS:", np.sqrt(np.mean(res**2)))
print("bias RMS:", np.sqrt(np.mean(b**2)))
print("highest-norm filters:")
for i in np.argsort(norms)[-8:][::-1]:
    print("filter", i)
    for c in range(3):
        print("RGB"[c], np.round(w[i,c],2))
