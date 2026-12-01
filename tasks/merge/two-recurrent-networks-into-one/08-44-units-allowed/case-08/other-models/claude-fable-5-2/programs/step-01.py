# WHY: Inspect the supplied weight arrays (shapes, norms, sparsity, rank structure) to find exact weight-level structure usable for merging.
import numpy as np, os
np.set_printoptions(precision=4, suppress=True, linewidth=200)
try:
    print(type(W), list(W.keys()) if hasattr(W, 'keys') else W)
except Exception as e:
    print("W not directly available:", e)
print(os.listdir('/work'))
for k in W.keys():
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "absmax %.4g" % np.abs(a).max(), "frac zero %.3f" % np.mean(a == 0), "fro %.4g" % np.linalg.norm(a))
H = 64
for p in ['A', 'B']:
    Wih = np.asarray(W[p + '_W_ih']); Whh = np.asarray(W[p + '_W_hh']); bih = np.asarray(W[p + '_b_ih']); bhh = np.asarray(W[p + '_b_hh']); V = np.asarray(W[p + '_V']); c = np.asarray(W[p + '_c'])
    print("=====", p)
    for g, name in enumerate(['r', 'z', 'n']):
        sl = slice(g * H, (g + 1) * H)
        print(name, "W_ih row norms:", np.round(np.linalg.norm(Wih[sl], axis=1), 3))
        print(name, "W_hh row norms:", np.round(np.linalg.norm(Whh[sl], axis=1), 3))
        print(name, "b_ih:", np.round(bih[sl], 3))
        print(name, "b_hh:", np.round(bhh[sl], 3))
        print(name, "W_hh col norms:", np.round(np.linalg.norm(Whh[sl], axis=0), 3))
        print(name, "sv W_hh:", np.round(np.linalg.svd(Whh[sl], compute_uv=False), 4))
        print(name, "sv W_ih:", np.round(np.linalg.svd(Wih[sl], compute_uv=False), 4))
    print("V col norms:", np.round(np.linalg.norm(V, axis=0), 3))
    print("sv V:", np.round(np.linalg.svd(V, compute_uv=False), 4))
    print("c:", c)
    print("sv full W_hh:", np.round(np.linalg.svd(Whh, compute_uv=False), 4))
