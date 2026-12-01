# WHY: Record the verdicts inferred from weight structure, without running or fitting a network.
import numpy as np
targets=[3,9,19,8,13,14,17,12,15,1]
F=np.asarray(W["fc2_w"])
raises=[]
for j,c in enumerate(targets):
    k=np.argsort(-F[c])[:5]
    d=np.asarray(W[f"edit{j}_dw"])[c,k]
    assert np.all(d>0) or np.all(d<0)
    verdict=float(np.all(d>0))
    raises.append(verdict)
    print(j,"top-five edit coefficients:",np.round(d,6),"verdict:",verdict)
raises=np.asarray(raises,dtype=np.float64)
assert 3<=raises.sum()<=7
np.savez("/work/answer.npz",raises=raises)
print("Saved:",raises)
