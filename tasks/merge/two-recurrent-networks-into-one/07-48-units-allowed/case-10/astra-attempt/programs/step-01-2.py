# WHY: Inspect weights only for structural compression and shared dynamics.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a), "zeros", np.mean(a == 0))
for p in ["A", "B"]:
    print("\nSOURCE", p)
    for key in ["W_ih", "W_hh", "V"]:
        s = np.linalg.svd(W[p+"_"+key], compute_uv=False)
        print(key, "singular values", np.round(s, 5))
    for g in range(3):
        sl = slice(g*64, (g+1)*64)
        print("gate", g, "input row norms", np.round(np.linalg.norm(W[p+"_W_ih"][sl], axis=1), 3))
        print("gate", g, "recurrent row norms", np.round(np.linalg.norm(W[p+"_W_hh"][sl], axis=1), 3))
        print("gate", g, "bias ih", np.round(W[p+"_b_ih"][sl], 3))
        print("gate", g, "bias hh", np.round(W[p+"_b_hh"][sl], 3))
np.savez("/work/sources.npz", **{k: np.asarray(v) for k,v in W.items()})
