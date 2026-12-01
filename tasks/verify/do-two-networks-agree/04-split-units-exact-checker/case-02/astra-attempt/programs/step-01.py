# WHY: Inspect weight structure and first-layer interval bounds to guide an exact algebraic certificate.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for n in ("A","B"):
    for l in range(1,5):
        w=np.asarray(W[f"{n}_W{l}"]); b=np.asarray(W[f"{n}_b{l}"])
        print(n,l,"W",w.shape,"nonzero",np.count_nonzero(w),"range",float(w.min()),float(w.max()),
              "b range",float(b.min()),float(b.max()))
    w=np.asarray(W[f"{n}_W1"]); b=np.asarray(W[f"{n}_b1"])
    r=np.sum(np.abs(w),axis=1)
    print(n,"layer 1 dead",np.sum(b+r<=0),"linear",np.sum(b-r>=0),"unstable",np.sum((b+r>0)&(b-r<0)))
np.savez("/work/weights_copy.npz", **{k:np.asarray(v) for k,v in W.items()})
print("Saved an unchanged local copy for symbolic analysis.")
