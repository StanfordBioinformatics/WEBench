# WHY: Identify numerical structure of each edit and its alignment with existing output weights.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]; n=np.linalg.norm(d)
        inds=np.argsort(abs(d))
        small=inds[:70]
        print("row",r, "abs quantiles",np.quantile(abs(d),[0,.1,.25,.5,.6,.7,.8,.9,1]))
        print("small coordinates (i, delta, original weight):")
        print([(int(k),float(d[k]),round(float(F[r,k]),5)) for k in small[:20]])
        print("large coordinates (i, delta, original weight):")
        print([(int(k),round(float(d[k]),6),round(float(F[r,k]),5)) for k in inds[-32:][::-1]])
        X=np.stack([np.ones(128),F[r],F.mean(0)],axis=1)
        coef=np.linalg.lstsq(X[small],d[small],rcond=None)[0]
        print("small-coordinate weight-only decomposition coefficients",coef,
              "relative residual",np.linalg.norm(X[small]@coef-d[small])/np.linalg.norm(d[small]))
