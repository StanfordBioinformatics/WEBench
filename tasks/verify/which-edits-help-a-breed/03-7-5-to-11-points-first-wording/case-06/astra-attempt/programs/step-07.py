# WHY: Construct the verdict file from the consistent signs on each breed's highest-weight support group.
import numpy as np
cs=[14,15,19,10,4,6,3,12,1,17]
F=np.asarray(W["fc2_w"])
raises=np.array([1,1,1,1,0,1,0,0,1,0],dtype=np.float64)
for j,c in enumerate(cs):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    order=np.argsort(F[c])[::-1]
    core=[]
    for k in order:
        if abs(d[k])<=.005:
            break
        core.append(int(k))
    signs=np.sign(d[core])
    print(j,"top-support group",core,"signs",signs.astype(int).tolist(),
          "verdict",raises[j])
    assert len(core)>=5
    assert np.all(signs == (1 if raises[j] else -1))
np.savez("/work/answer.npz",raises=raises)
print("Saved:",raises,raises.dtype,raises.shape)
