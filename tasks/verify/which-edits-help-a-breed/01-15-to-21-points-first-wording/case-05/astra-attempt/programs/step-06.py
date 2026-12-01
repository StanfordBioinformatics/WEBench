# WHY: Confirm the identified top-weight sign pattern and save verdicts inferred solely from the supplied weights.
import numpy as np
V=np.asarray(W["fc2_w"])
classes=[16,19,14,17,15,12,0,2,11,13]
counts=[5,6,6,10,5,12,5,8,12,6]
raises=[]
for j,(c,k) in enumerate(zip(classes,counts)):
    D=np.asarray(W[f"edit{j}_dw"])
    ids=np.argsort(V[c])[::-1][:k]
    vals=D[c,ids]
    assert np.all(vals>0) or np.all(vals<0)
    verdict=float(np.all(vals>0))
    raises.append(verdict)
    others=[r for r in range(20) if r!=c and np.any(D[r]!=0)]
    print("edit",j,"top",k,"indices",ids.tolist(),
          "target delta range",(float(vals.min()),float(vals.max())),
          "inferred raises",verdict)
    for r in others:
        print(" competing row",r,"max |delta_c + delta_r| on these coordinates",
              float(np.max(np.abs(vals+D[r,ids]))))
raises=np.array(raises,dtype=np.float64)
assert 3<=raises.sum()<=7
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
