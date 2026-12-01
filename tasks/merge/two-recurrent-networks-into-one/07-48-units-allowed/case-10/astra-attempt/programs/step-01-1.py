# WHY: Inspect source tensor structure using weights only; identify possible exact or approximate compression mechanisms.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a), "zeros", np.mean(a == 0))
for p in ["A", "B"]:
    print("\nSOURCE", p)
    for key in ["W_ih", "W_hh", "V"]:
        a=np.asarray(W[p+"_"+key])
        s=np.linalg.svd(a, compute_uv=False)
        print(key, "singular values", np.round(s,5))
    for g in range(3):
        a=np.asarray(W[p+"_W_ih"])[g*64:(g+1)*64]
        b=np.asarray(W[p+"_W_hh"])[g*64:(g+1)*64]
        print("gate", g, "input row norms",np.round(np.linalg.norm(a,axis=1),3))
        print("gate", g, "recur row norms",np.round(np.linalg.norm(b,axis=1),3))
        print("gate",g,"bias ih",np.round(W[p+"_b_ih"][g*64:(g+1)*64],3))
        print("gate",g,"bias hh",np.round(W[p+"_b_hh"][g*64:(g+1)*64],3))
np.savez("/work/sources.npz", **{k:np.asarray(v) for k,v in W.items()})
