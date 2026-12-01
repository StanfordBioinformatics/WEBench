# WHY: Record verdicts from the strongest class-weight coordinates, without running a network.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[8,17,3,9,19,0,13,11,12,15]
raises=np.empty(10,dtype=np.float64)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    top=np.argsort(F[c])[-6:]
    signs=np.sign(D[c,top])
    assert np.all(signs==signs[0]) and signs[0]!=0
    raises[j]=float(signs[0]>0)
    competitors=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    for r in competitors:
        if r!=c:
            assert np.allclose(D[r,top],-D[c,top],rtol=1e-10,atol=1e-12)
    print(j, "top-six edit signs:", signs.astype(int), "verdict:", raises[j])
assert 3 <= raises.sum() <= 7
np.savez("/work/answer.npz",raises=raises)
print("Saved:",raises)
