# WHY: Separate small and large edit coefficients and test weight-only relationships with output rows.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
targets=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        d=D[k]; small=abs(d)<.01
        print("\nedit,row",j,k,"small count",small.sum(),"small signs",np.sum(d[small]>0),np.sum(d[small]<0),
              "small mean",np.mean(d[small]))
        print("correlation small with target/row",np.corrcoef(d[small],F[c,small])[0,1],np.corrcoef(d[small],F[k,small])[0,1])
        print("small range",d[small].min(),d[small].max())
        print("all and small dot positive target",d@np.maximum(F[c],0),d[small]@np.maximum(F[c,small],0))
        print("non-small count, target weight mean",np.sum(~small),np.mean(F[c,~small]))
        print("first 20 small [index, delta, target weight]",np.round(np.column_stack([np.where(small)[0],d[small],F[c,small]])[:20],6))
