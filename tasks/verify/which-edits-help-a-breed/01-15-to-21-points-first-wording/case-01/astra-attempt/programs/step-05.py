# WHY: Measure signs on the highest-weight breed features and compare target-versus-competitor margins using weights alone.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
targets=[8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    changed=np.flatnonzero(np.linalg.norm(D,axis=1))
    ix=np.argsort(F[c])[::-1]
    print("\nEDIT",j,"breed",c,"changed",changed)
    print("top 16 breed-feature indices",ix[:16])
    print("breed weights",np.round(F[c,ix[:16]],5))
    for r in changed:
        print("row",r,"edits",np.round(D[r,ix[:16]],5))
        print("signed projection onto top k breed weights:",
              [(k,round(D[r,ix[:k]]@F[c,ix[:k]],5)) for k in [5,8,10,12,16,20,32,64]])
    if j>=5:
        print("largest |target edits|: (feature, target weight, edit, fc1 row-sum)")
        v=D[c]
        inds=np.argsort(abs(v))[::-1][:28]
        print([(int(k),round(F[c,k],4),round(v[k],4),round(A[k].sum(),2)) for k in inds])
