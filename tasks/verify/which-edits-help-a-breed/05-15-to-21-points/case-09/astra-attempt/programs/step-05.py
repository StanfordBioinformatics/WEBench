# WHY: Inspect coefficient scales and paired-row structure directly from the edit tensors.
import numpy as np
A=W['fc1_w']; F=W['fc2_w']; a=W['fc1_b']
cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=W[f'edit{j}_dw']; rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    print("\nEDIT",j,"target",c,"rows",rows)
    mx=np.max(abs(D),axis=0)
    print("Coefficient absolute quantiles",np.quantile(mx,[0,.1,.25,.5,.6,.7,.8,.9,1]))
    for k in np.argsort(mx)[::-1][:42]:
        print(f"{k:3d} sumA {A[k].sum():6.2f} : "+
              " ".join(f"row{r} {D[r,k]:+.7f} F {F[r,k]:+.4f}" for r in rows))
    small=mx<np.quantile(mx,.5)
    for r in rows:
        d=D[r]
        print("small row",r,"min/max/mean",d[small].min(),d[small].max(),d[small].mean(),
              "posfrac",np.mean(d[small]>0),"corrF",np.corrcoef(d[small],F[r,small])[0,1])
