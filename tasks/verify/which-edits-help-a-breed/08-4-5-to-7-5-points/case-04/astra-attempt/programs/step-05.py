# WHY: Check robustness of the inferred signs using only output-weight-derived directions, then write the verdict vector.
import numpy as np
Z=np.load("/work/weights_copy.npz")
V=Z["fc2_w"]
cs=[1,12,19,16,3,6,7,14,5,13]
raises=np.array([0,1,1,1,0,1,1,0,1,0],dtype=np.float64)
print("Weight-only support alignment analysis")
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]
    d=D[c]
    positive_direction=np.maximum(V[c],0)
    raw_score=d@positive_direction
    centered_score=d@np.maximum(V[c]-V.mean(axis=0),0)
    top_scores=[]
    for k in [4,8,12,16,24]:
        ix=np.argsort(V[c])[-k:]
        top_scores.append(float(d[ix]@np.maximum(V[c,ix],0)))
    other=np.flatnonzero(np.any(D!=0,axis=1)&(np.arange(20)!=c))
    pair_scores={int(r):float((d-D[r])@positive_direction) for r in other}
    print(j,"positive-row score",round(float(raw_score),6),
          "centered-positive score",round(float(centered_score),6),
          "top-k scores",np.round(top_scores,6),
          "changed-competitor margin scores",pair_scores)
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
print("These are weight-based inferences; no photographs or network executions were used.")
