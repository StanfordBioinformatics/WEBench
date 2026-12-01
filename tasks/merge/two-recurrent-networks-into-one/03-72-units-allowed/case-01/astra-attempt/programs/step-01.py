# WHY: Inspect supplied weight tensors for algebraic structure; no network is run.
import numpy as np
print("Keys:", sorted(W.keys()))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()),
          "norm", np.linalg.norm(a), "zeros", np.count_nonzero(a == 0), "/", a.size)
for s in ["A", "B"]:
    print("\nSOURCE", s)
    wi, wh, v = [np.asarray(W[s+"_"+k]) for k in ["W_ih", "W_hh", "V"]]
    for g in range(3):
        print("gate", g, "input row norms:", np.round(np.linalg.norm(wi[g*64:(g+1)*64], axis=1), 5))
        print("gate", g, "recurrent singular values:", np.round(np.linalg.svd(wh[g*64:(g+1)*64], compute_uv=False), 5))
    print("output column norms:", np.round(np.linalg.norm(v, axis=0), 5))
