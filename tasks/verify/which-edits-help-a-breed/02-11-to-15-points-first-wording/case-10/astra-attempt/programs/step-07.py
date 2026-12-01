# WHY: Check robustness of the inferred signs using only target-supporting output-weight coordinates.
import numpy as np
A=np.asarray(W["fc2_w"])
Ac=A-A.mean(axis=0,keepdims=True)
F=np.asarray(W["fc1_w"])
targets=[14,11,2,13,1,3,17,16,12,19]
print("Threshold diagnostics: selected count, positive/negative edit counts, weighted target change, worst changed-rival margin")
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    others=[k for k in np.flatnonzero(np.linalg.norm(D,axis=1)>0) if k!=c]
    print("edit",j)
    for t in [.08,.09,.10,.11,.12]:
        # Large coefficients identify the sparse component rather than the tiny dense background.
        mask=(Ac[c]>t)&(abs(d)>.004)&(F.sum(axis=1)>-2)
        v=np.where(mask,Ac[c],0)
        target=float(d@v)
        margins=[float((d-D[k])@v) for k in others]
        print(t, int(mask.sum()), int(np.sum(d[mask]>0)), int(np.sum(d[mask]<0)),
              round(target,6), [round(z,6) for z in margins])
    top=np.argsort(Ac[c])[-16:]
    print("top-16 large-edit signs",[(int(i),round(float(d[i]),5)) for i in top if abs(d[i])>.004])
