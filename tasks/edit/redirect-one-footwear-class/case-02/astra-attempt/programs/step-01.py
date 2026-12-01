# WHY: Inspect supplied arrays and output-layer feature associations without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
a=np.asarray(W["W3"])
print("b3",W["b3"])
print("edit_spec",W["edit_spec"])
for c in (5,7,9):
    ix=np.argsort(a[c]-np.max(np.delete(a,c,axis=0),axis=0))[-20:][::-1]
    print("class",c,"top distinctive h2")
    for j in ix: print(int(j), np.round(a[:,j],3))
