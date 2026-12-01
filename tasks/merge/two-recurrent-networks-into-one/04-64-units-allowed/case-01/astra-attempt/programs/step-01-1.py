# WHY: Inspect weight structure to identify possible exact reductions or shared recurrent units.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for p in ("A","B"):
    print("\nSOURCE", p)
    for name in ("W_ih","W_hh","b_ih","b_hh","V","c"):
        a=np.asarray(W[p+"_"+name])
        print(name, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a),
              "zeros", np.sum(a==0))
    for name in ("W_ih","W_hh"):
        a=np.asarray(W[p+"_"+name])
        for g in range(3):
            s=np.linalg.svd(a[g*64:(g+1)*64],compute_uv=False)
            print(name, "rzn"[g], "sv", np.round(s,5))
    print("biases",np.round(W[p+"_b_ih"].reshape(3,64),3))
    print("recurrent biases",np.round(W[p+"_b_hh"].reshape(3,64),3))
os.makedirs("/work",exist_ok=True)
np.savez("/work/sources.npz",**{k:np.asarray(v) for k,v in W.items()})
