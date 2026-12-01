# WHY: Audit the class-aligned edit components and save the inferred verdict vector.
import numpy as np
from pathlib import Path
F=W['fc2_w']
cs=[15,19,2,17,16,0,3,14,6,10]
raises=np.array([0,0,0,1,1,0,1,1,0,1],dtype=np.float64)
print("payload_audit_and_answer")
for j,c in enumerate(cs):
    D=W[f'edit{j}_dw']
    order=np.argsort(F[c])[::-1]
    support=[]
    for k in order:
        if F[c,k]<=0 or abs(D[c,k])<0.01:
            break
        support.append(int(k))
    vals=D[c,support]
    rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    others=rows[rows!=c]
    paired_error=None
    if len(others)==1:
        paired_error=float(np.max(abs(vals+D[others[0],support])))
    print(j,"leading-feature count",len(support),
          "coefficient signs",np.unique(np.sign(vals)).tolist(),
          "paired opposite residual",paired_error,
          "verdict",raises[j])
Path('/work').mkdir(exist_ok=True)
np.savez('/work/answer.npz',raises=raises)
print("Saved",raises,"dtype",raises.dtype)
