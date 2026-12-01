# WHY: Record robust weight-alignment diagnostics and save the inferred verdicts; no network is evaluated.
import numpy as np
F=np.asarray(W["fc2_w"])
Fc=F-F.mean(axis=0)
targets=[3,9,19,8,13,14,17,12,15,1]
print("Robust alignment summary: edit, target-row scores, target-minus-other-row scores")
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    p=np.maximum(Fc[c],0)
    other=[r for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0) if r!=c]
    target_scores=[]
    margin_scores=[]
    for cap in [.01,.03,.1]:
        dc=np.clip(D[c],-cap,cap)
        target_scores.append(dc@p)
        margin_scores.append((dc-np.clip(D[other[0]],-cap,cap))@p if other else dc@p)
    print(j,np.round(target_scores,6),np.round(margin_scores,6))
raises=np.array([1,0,0,1,1,1,0,1,1,1],dtype=np.float64)
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
