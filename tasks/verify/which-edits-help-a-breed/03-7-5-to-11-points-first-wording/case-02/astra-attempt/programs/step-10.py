# WHY: Detect exact algebraic structure in edit entries selected by classifier-weight rank; only weights are compared.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(cs):
    E=np.asarray(W[f"edit{j}_dw"])
    order=np.argsort(F[c])
    print("\nEDIT",j,"bottom 24: index, original weight, target edit")
    print(np.round(np.column_stack([order[:24],F[c,order[:24]],E[c,order[:24]]]),6))
    for n in [10,12,14,16]:
        ix=order[:n]
        if np.any(np.max(np.abs(E[:,ix]),axis=0)<.004):
            continue
        X=np.stack([F[c,ix]**k for k in range(5)],axis=1)
        for r in np.flatnonzero(np.linalg.norm(E,axis=1)):
            d=E[r,ix]
            stats=[]
            for degree in [1,2,3,4]:
                coef=np.linalg.lstsq(X[:,:degree+1],d,rcond=None)[0]
                stats.append(np.linalg.norm(d-X[:,:degree+1]@coef)/np.linalg.norm(d))
            print("bottom",n,"row",r,"relative residual deg1..4",np.round(stats,9))
