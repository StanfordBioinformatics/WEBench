# WHY: Inspect only weight tensors for structural redundancy and possible exact merge mechanisms.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a),
          "zeros", np.sum(a == 0))
for p in ["A", "B"]:
    print("\nSOURCE", p)
    for k in ["W_ih", "W_hh", "V"]:
        a = np.asarray(W[p+"_"+k])
        s = np.linalg.svd(a, compute_uv=False)
        print(k, "singular values:", np.round(s, 6))
    wh = np.asarray(W[p+"_W_hh"]).reshape(3,64,64)
    wi = np.asarray(W[p+"_W_ih"]).reshape(3,64,8)
    for g in range(3):
        print("gate",g,"row norms hh:",np.round(np.linalg.norm(wh[g],axis=1),4))
        print("gate",g,"row norms ih:",np.round(np.linalg.norm(wi[g],axis=1),4))
