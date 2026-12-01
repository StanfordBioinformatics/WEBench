# WHY: Confirm sign consistency across weight-only target-support summaries and save the verdict vector.
import numpy as np
A=np.asarray(W["fc2_w"])
cs=[8,17,3,9,19,0,13,11,12,15]
raises=np.array([1,1,0,1,1,1,0,1,0,1],dtype=np.float64)
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    others=[r for r in np.flatnonzero(np.linalg.norm(D,axis=1)) if r!=c]
    direction=D[c] if not others else D[c]-D[others[0]]
    scores=[]
    for n in [4,6,8,10]:
        ix=np.argsort(A[c])[-n:]
        scores.append(float(direction[ix]@A[c,ix]))
    print("edit",j,"top-4/6/8/10 weight-alignment scores",np.round(scores,6),
          "verdict",int(raises[j]))
    assert all((s>0)==bool(raises[j]) for s in scores)
np.savez("/work/answer.npz",raises=raises)
print("Saved",raises)
