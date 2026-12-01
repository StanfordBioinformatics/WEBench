# WHY: Summarize weight-only support alignments and save the inferred verdict vector in the required format.
import numpy as np
F=np.asarray(W["fc2_w"])
Fc=F-F.mean(axis=0)
targets=[16,19,14,17,15,12,0,2,11,13]
raises=np.array([0,0,1,1,1,1,0,1,0,1],dtype=np.float64)
print("Weight-support audit: edit, target, centered top-4/8/12/20 scores")
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    other=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12)
    other=other[other!=c]
    v=D[c].copy()
    if len(other):
        v-=D[other].mean(axis=0)
    order=np.argsort(Fc[c])[::-1]
    scores=[]
    for n in [4,8,12,20]:
        k=order[:n]
        scores.append(float(v[k]@np.maximum(Fc[c,k],0)))
    print(j,c,np.round(scores,6).tolist(),"verdict",int(raises[j]))
    assert all((s>0)==bool(raises[j]) for s in scores)
np.savez("/work/answer.npz",raises=raises)
with np.load("/work/answer.npz") as z:
    print("Saved:",z.files,z["raises"],z["raises"].dtype,z["raises"].shape)
