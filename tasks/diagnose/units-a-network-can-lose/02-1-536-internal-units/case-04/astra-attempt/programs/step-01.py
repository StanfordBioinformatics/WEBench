# WHY: Inspect supplied weights, sparsity, and domain; no network evaluation.
import numpy as np
print("W type",type(W))
print("keys",list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"range",a.min(),a.max(),"nonzero",np.count_nonzero(a))
print("lo",W["lo"])
print("hi",W["hi"])
for k in ["W1","b1","W2","b2","W3"]:
    a=np.asarray(W[k])
    v,c=np.unique(a,return_counts=True)
    print(k,"unique",len(v),"most common", sorted(zip(c.tolist(),v.tolist()),reverse=True)[:25])
np.savez("/work/source_copy.npz",**{k:W[k] for k in W})
