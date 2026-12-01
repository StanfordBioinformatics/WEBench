# WHY: Inspect the supplied weight tensors and their geometry; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"range",float(a.min()),float(a.max()),"norm",float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
for head in ["A","B"]:
    F=np.asarray(W[f"{head}_fc1_w"])
    b=np.asarray(W[f"{head}_fc1_b"])
    O=np.asarray(W[f"{head}_fc2_w"])
    print("\nHEAD",head)
    print("fc1 row norm quantiles", np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 row mean quantiles", np.quantile(F.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 biases",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
    print("positive weights fraction",np.mean(F>0),"all pos rows",sum(np.all(F>=0,axis=1)))
    print("singular values fc1",np.round(np.linalg.svd(F,compute_uv=False)[:30],3))
    On=O-O.mean(axis=0,keepdims=True)
    print("centered fc2 column norms",np.quantile(np.linalg.norm(On,axis=0),[0,.1,.25,.5,.75,.9,1]))
    Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
    C=Fn@Fn.T-np.eye(128)*2
    print("closest cosine",np.quantile(C.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
