# WHY: Compare target-row edits with the strongest original target-class weights, using weights only.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    idx=np.argsort(F[c])[::-1][:16]
    print("\nEDIT",j,"target",c)
    print("coordinate :",idx)
    print("original   :",np.round(F[c,idx],6))
    print("edit       :",np.round(D[c,idx],6))
    changed=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12)
    if len(changed)==2:
        k=next(k for k in changed if k!=c)
        core=np.flatnonzero(np.abs(D[c]+D[k])<1e-12)
        ranks=np.argsort(np.argsort(-F[c]))[core]+1
        print("opposite-core ranks:",np.sort(ranks))
    else:
        # The first gap above the widespread, approximately .003-scale component.
        strong=idx[np.abs(D[c,idx])>.004]
        print("strong target-feature changes:",strong,
              "signs:",np.sign(D[c,strong]).astype(int))
