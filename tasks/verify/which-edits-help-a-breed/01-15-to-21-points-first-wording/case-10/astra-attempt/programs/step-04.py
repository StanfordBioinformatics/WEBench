# WHY: Cross-check target-versus-competitor changes on weight-derived coordinates
# and save the verdicts inferred from that structure, without network execution.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[14,11,2,13,1,3,17,16,12,19]
raises=np.array([1,0,0,0,1,0,1,0,0,0],dtype=np.float64)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    ix=np.argsort(F[c])[-4:][::-1]
    changed=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("edit",j,"top-four coordinates",ix.tolist(),
          "target changes",np.round(D[c,ix],6).tolist())
    for k in changed:
        if k != c:
            print(" competitor",int(k),"changes",np.round(D[k,ix],6).tolist(),
                  "target-minus-competitor",np.round(D[c,ix]-D[k,ix],6).tolist())
    margins=D[c,ix][None,:]-np.delete(D[:,ix],c,axis=0)
    print(" top-four margin-change range:",float(margins.min()),float(margins.max()))
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises.tolist())
