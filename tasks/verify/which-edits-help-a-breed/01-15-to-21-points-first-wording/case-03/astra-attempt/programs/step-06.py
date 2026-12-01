# WHY: Final weight-only signal audit and creation of the required verdict file.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[17,13,2,7,18,4,0,12,14,8]
raises=np.array([0,0,0,1,0,1,0,0,0,1],dtype=np.float64)
print("SIGNAL-AUDIT: edit, leading support count, sign, competitor antisymmetry error")
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    order=np.argsort(F[c])[::-1]
    sign=1 if raises[j] else -1
    k=0
    for i in order:
        if sign*D[c,i] <= .01:
            break
        k+=1
    support=order[:k]
    others=[r for r in range(20) if r!=c and np.any(D[r]!=0)]
    err=max((np.max(np.abs(D[c,support]+D[r,support])) for r in others),default=0.0)
    print(j,k,sign,float(err))
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
