# WHY: First look at the head weights (weights-only statistics): scales, fc2 row means/norms/biases, Gram/cosines of fc2 rows, fc1 row-mean distribution and singular spectrum, to see the signature left by the faulty fine-tune.
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
try:
    keys = list(W.keys())
except Exception as e:
    print("W access error", e); keys = []
print(keys)
for k in keys:
    a = np.asarray(W[k]); print(k, a.shape, a.dtype, "mean %.4f std %.4f min %.4f max %.4f" % (a.mean(), a.std(), a.min(), a.max()))
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
M = np.asarray(W['mislabel_matrix'])
print("mislabel matrix:\n", M.astype(int))
print("fc2_b:", fc2_b)
print("fc2 row means:", fc2_w.mean(1))
print("fc2 row medians:", np.median(fc2_w, 1))
print("fc2 row std:", fc2_w.std(1))
print("fc2 row norms:", np.linalg.norm(fc2_w, axis=1))
print("fc2 row frac positive:", (fc2_w > 0).mean(1))
G = fc2_w @ fc2_w.T
dn = np.sqrt(np.diag(G))
print("fc2 cosine matrix:\n", G / np.outer(dn, dn))
c = fc2_w - fc2_w.mean(1, keepdims=True)
Gc = c @ c.T; dc = np.sqrt(np.diag(Gc))
print("fc2 row-centered correlation matrix:\n", Gc / np.outer(dc, dc))
print("fc2 column-sum stats: mean %.4f std %.4f" % (fc2_w.sum(0).mean(), fc2_w.sum(0).std()))
print("fc1_b stats: mean %.4f std %.4f min %.4f max %.4f" % (fc1_b.mean(), fc1_b.std(), fc1_b.min(), fc1_b.max()))
rm = fc1_w.mean(1)
print("fc1 row means: mean %.4f std %.4f" % (rm.mean(), rm.std()))
print("fc1 row means sorted:", np.sort(rm))
print("fc1 col means sorted:", np.sort(fc1_w.mean(0)))
print("fc1 row norms sorted:", np.sort(np.linalg.norm(fc1_w, axis=1)))
s = np.linalg.svd(fc1_w, compute_uv=False)
print("fc1 singular values:", s[:30], "...", s[-5:])
s2 = np.linalg.svd(fc2_w, compute_uv=False)
print("fc2 singular values:", s2)
print("attn_q stats:", np.asarray(W['attn_q']).mean(), np.asarray(W['attn_q']).std())
