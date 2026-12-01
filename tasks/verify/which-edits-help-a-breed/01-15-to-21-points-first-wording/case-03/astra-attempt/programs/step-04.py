# WHY: Decompose edit coefficients by magnitude and compare them with classifier weights.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[17,13,2,7,18,4,0,12,14,8]
Ds=np.stack([W[f"edit{j}_dw"] for j in range(10)])
common=np.flatnonzero(np.max(np.abs(Ds),axis=(0,1))<.005)
print("Common small columns",common)
for j,c in enumerate(cs):
    D=Ds[j]; d=D[c]
    print("\nEDIT",j,"target",c)
    print("quantiles abs",np.round(np.quantile(abs(d),[0,.1,.25,.5,.75,.9,.95,1]),6))
    for maskname,mask in [
        ("positive F",F[c]>0),
        ("negative F",F[c]<=0),
        ("positive centered F",F[c]>F.mean(axis=0)),
        ("small |d|",abs(d)<.005),
        ("mid |d|",(abs(d)>=.005)&(abs(d)<.1)),
        ("large |d|",abs(d)>=.1)]:
        print(maskname,"n",mask.sum(),"d sum",round(d[mask].sum(),5),
              "dot F",round(d[mask]@F[c,mask],6),
              "dot F+",round(d[mask]@np.maximum(F[c,mask],0),6))
    ids=np.argsort(F[c])[::-1][:20]
    print("largest F coefficients: index F d")
    print(np.round(np.column_stack([ids,F[c,ids],d[ids]]),5))
    print("common small d",np.round(d[common],6))
