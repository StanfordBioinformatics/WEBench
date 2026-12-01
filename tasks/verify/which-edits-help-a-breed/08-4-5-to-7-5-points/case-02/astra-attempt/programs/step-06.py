# WHY: Record verdicts inferred from the weight-only structure, and summarize the signed target-feature components used.
import numpy as np
F=np.asarray(W["fc2_w"])
classes=[3,8,14,10,12,6,11,5,9,2]
raises=[]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    if len(rows)==2:
        other=next(int(r) for r in rows if r!=c)
        support=np.flatnonzero(D[c]==-D[other])
    else:
        order=np.argsort(-F[c])
        n=0
        while n<len(order) and abs(D[c,order[n]])>.004:
            n+=1
        support=order[:n]
    coefficients=D[c,support]
    assert len(support)>0
    assert np.all(coefficients>0) or np.all(coefficients<0)
    verdict=float(np.all(coefficients>0))
    raises.append(verdict)
    print("edit",j,"support size",len(support),
          "signed-component sum",float(coefficients.sum()),
          "inferred raises",verdict)
raises=np.asarray(raises,dtype=np.float64)
assert np.array_equal(raises,np.array([1,1,0,1,1,1,1,0,0,1],dtype=np.float64))
np.savez("/work/answer.npz",raises=raises)
print("Saved:",raises)
