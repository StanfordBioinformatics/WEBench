# WHY: Aggregate existing EXECUTE measurements and inspect weight-only head geometry; no fitting or network execution.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4, suppress=True)
L = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,19)])
P = softmax(L.astype(np.float64), axis=-1)
print("Flip/shift mean, per photo:\n", P.mean(axis=0))
print("Flip/shift mean, per breed:\n", P.mean(axis=0).reshape(8,2,8).mean(axis=1))
print("Unflipped means:\n", P[:9].mean(axis=0).reshape(8,2,8).mean(axis=1))
print("Flipped means:\n", P[9:].mean(axis=0).reshape(8,2,8).mean(axis=1))
np.save("/work/probabilities_18.npy", P)

A = np.asarray(W["fc2_w"],dtype=np.float64)
B = np.asarray(W["fc1_w"],dtype=np.float64)
for name, M in (("fc2",A),("fc2@fc1 (linear weight product only)", A@B)):
    M = M-M.mean(axis=0,keepdims=True)
    norms=np.linalg.norm(M,axis=1)
    print(name, "centered row norms:",norms)
    print("Row cosine matrix:\n", M@M.T/(norms[:,None]*norms[None,:]))
    print("Singular values:",np.linalg.svd(M,compute_uv=False))
print("fc2 bias:", W["fc2_b"])
