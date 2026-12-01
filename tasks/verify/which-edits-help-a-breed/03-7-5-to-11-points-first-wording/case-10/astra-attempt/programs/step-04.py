# WHY: Examine sparsity and relationships among edit coefficients and existing weights only.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
cs=[14,11,2,13,1,3,17,16,12,19]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"breed",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        support=np.flatnonzero(d!=0)
        print("row",r,"support",len(support),"positive",np.sum(d>0),"negative",np.sum(d<0))
        print("coefficients:",[(int(k),round(float(d[k]),6)) for k in support])
        dirs={
            "fc2 target":F[c],
            "fc2 target positive":np.maximum(F[c],0),
            "fc2 target centered":F[c]-F.mean(axis=0),
            "fc1 row sum":A.sum(axis=1),
            "fc1 bias":a,
            "fc2 column norm":np.linalg.norm(F,axis=0),
            "fc2 column sum":F.sum(axis=0)
        }
        print("direction products",{name:round(float(d@v),6) for name,v in dirs.items()})
print("\nconv6 bias",np.round(W["conv6_b"],4))
print("conv6 output row norms",np.round(np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),4))
