# WHY: inspect the supplied weights (fc2 rows, biases, redirect list, pair geometry) to design the merged output layer; weights-only analysis
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
try:
    keys = list(W.keys())
except Exception as e:
    print("W access error", e); keys = []
print(keys)
for k in keys:
    a = np.asarray(W[k]); print(k, a.shape, a.dtype, float(np.abs(a).max()))
fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b']); red = np.asarray(W['redirect']).astype(int)
print("redirect:\n", red.T)
print("fc2_b:", fc2_b)
print("row norms:", np.linalg.norm(fc2_w, axis=1))
print("mean row norm:", np.linalg.norm(fc2_w.mean(0)), " sum of biases:", fc2_b.sum())
Wc = fc2_w - fc2_w.mean(0, keepdims=True)
print("centered row norms:", np.linalg.norm(Wc, axis=1))
G = Wc @ Wc.T
d = np.sqrt(np.diag(G)); C = G / np.outer(d, d)
print("cosine matrix of centered rows:")
print(C)
names = ["Bengal","Birman","Bombay","BritishSH","EgyptMau","Ragdoll","AmBulldog","PitBull","Basset","Beagle","Cocker","Setter","Havanese","Keeshond","Leonberger","MinPin","Newfoundland","Pomeranian","Pug","Yorkie"]
for s, t in red:
    row = C[s].copy(); row[s] = -9
    rank = int((row > C[s, t]).sum()) + 1
    row2 = C[t].copy(); row2[t] = -9
    rank2 = int((row2 > C[t, s]).sum()) + 1
    print(f"{names[s]:>12s}({s}) -> {names[t]:<12s}({t}): cos={C[s,t]:+.3f} rank of t among s's neighbours={rank}, rank of s among t's={rank2}, |ws-wt|^2={np.sum((fc2_w[s]-fc2_w[t])**2):.3f}, b_s={fc2_b[s]:+.3f}, b_t={fc2_b[t]:+.3f}")
sv = np.linalg.svd(Wc, compute_uv=False)
print("singular values of centered fc2:", sv)
print("fc1_b stats:", np.asarray(W['fc1_b']).mean(), np.asarray(W['fc1_b']).std(), " fc1_w row norms mean:", np.linalg.norm(np.asarray(W['fc1_w']), axis=1).mean())
print("sign stats of fc2_w: frac positive", (fc2_w > 0).mean(), " column means abs:", np.abs(fc2_w.mean(0)).mean(), " col std mean:", fc2_w.std(0).mean())
