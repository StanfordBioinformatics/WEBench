# WHY: class_alignment_summary — summarize class-associated weight changes and save the inferred verdict vector.
import numpy as np
A=np.asarray(W["fc2_w"])
targets=[16,19,14,17,15,12,0,2,11,13]
raises=[]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    scores=[]
    for threshold in [.075,.085,.10]:
        direction=np.where(A[c]>threshold,A[c],0.0)
        scores.append(float(D[c]@direction))
    sign=int(scores[-1]>0)
    assert all((s>0)==bool(sign) for s in scores)
    core=(A[c]>.10)&(abs(D[c])>.005)
    rivals=[int(r) for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0) if r!=c]
    rival_info=[]
    for r in rivals:
        rival_info.append((r,float(D[r]@np.where(A[c]>.10,A[c],0.0)),
                           bool(np.all(D[r,core]==-D[c,core]))))
    print(j,"target",c,"alignment scores",np.round(scores,6),
          "core count",int(core.sum()),"rivals",rival_info,"verdict",sign)
    raises.append(float(sign))
raises=np.asarray(raises,dtype=np.float64)
np.savez("/work/answer.npz",raises=raises)
print("saved raises:",raises)
