# WHY: Inspect fc2/fc1 weight statistics (row norms, biases, cosine similarity of paired vs unpaired breed rows) to decide how to merge breed rows into class rows. Weights-only analysis.
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
try:
    W
except NameError:
    import glob, os
    print("W not preloaded; files:", glob.glob('/work/*'), glob.glob('./*'))
    raise
print({k: (W[k].shape, W[k].dtype) for k in W})
fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b'])
fc1_w = np.array(W['fc1_w']); fc1_b = np.array(W['fc1_b'])
names = ["Abyssinian","Birman","Bombay","Egyptian Mau","Ragdoll","Russian Blue","American Bulldog","American Pit Bull Terrier","Boxer","Havanese","Japanese Chin","Keeshond","Leonberger","Miniature Pinscher","Newfoundland","Pomeranian","Pug","Samoyed","Staffordshire Bull Terrier","Yorkshire Terrier"]
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
print("fc2_b:", fc2_b)
print("fc2 row norms:", np.linalg.norm(fc2_w,axis=1))
print("fc2 col norms (per hidden unit) sorted:", np.sort(np.linalg.norm(fc2_w,axis=0)))
print("fc1_b stats: min %.3f max %.3f mean %.3f" % (fc1_b.min(), fc1_b.max(), fc1_b.mean()))
print("fc1 row norms sorted:", np.sort(np.linalg.norm(fc1_w,axis=1)))
Wc = fc2_w - fc2_w.mean(0, keepdims=True)
G = Wc @ Wc.T
d = np.sqrt(np.diag(G))
C = G / np.outer(d, d)
print("cosine matrix of centered fc2 rows:")
print(C)
print("raw cosine matrix of fc2 rows:")
Gr = fc2_w @ fc2_w.T; dr = np.sqrt(np.diag(Gr)); Cr = Gr/np.outer(dr,dr)
print(Cr)
for ci,(a,b) in enumerate(classes):
    # rank of partner among the other 19 by centered cosine
    order_a = np.argsort(-C[a]); order_a = [o for o in order_a if o != a]
    order_b = np.argsort(-C[b]); order_b = [o for o in order_b if o != b]
    print("class %d: %s + %s  cos(centered)=%.3f cos(raw)=%.3f  rank of partner for a: %d, for b: %d; nearest to a: %s, nearest to b: %s" % (
        ci, names[a], names[b], C[a,b], Cr[a,b], order_a.index(b)+1, order_b.index(a)+1, names[order_a[0]], names[order_b[0]]))
print("singular values of fc2_w:", np.linalg.svd(fc2_w, compute_uv=False))
print("singular values of centered fc2_w:", np.linalg.svd(Wc, compute_uv=False))
