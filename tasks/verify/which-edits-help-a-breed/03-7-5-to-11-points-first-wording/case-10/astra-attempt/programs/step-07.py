# WHY: Save verdicts from the consistent weight-only alignment analysis.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[14,11,2,13,1,3,17,16,12,19]
cutoffs=[3,5,7,9,11,15,20,32]
raises=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    order=np.argsort(F[c])[::-1]
    signs=[]
    for n in cutoffs:
        k=order[:n]
        score=D[c,k]@np.maximum(F[c,k],0)
        signs.append(int(score>0))
    assert len(set(signs))==1
    raises.append(float(signs[0]))
raises=np.asarray(raises,dtype=np.float64)
assert np.array_equal(raises,[1,0,0,0,1,0,1,0,0,0])
np.savez("/work/answer.npz",raises=raises)
print("raises:",raises)
