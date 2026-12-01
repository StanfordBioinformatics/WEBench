# WHY: Record the weight-only sign evidence and save the inferred verdict vector.
import numpy as np
targets=[16,19,14,17,15,12,0,2,11,13]
F=np.asarray(W["fc2_w"])
raises=np.array([0,0,1,1,1,1,0,1,0,1],dtype=np.float64)
for j,c in enumerate(targets):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    order=np.argsort(F[c])[::-1]
    sign=1 if d[order[0]]>0 else -1
    prefix=[]
    for k in order:
        if F[c,k]<=0 or sign*d[k]<=0.005:
            break
        prefix.append(int(k))
    assert int(sign>0)==int(raises[j])
    print("edit",j,"sign",sign,"strong-feature prefix",prefix)
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
