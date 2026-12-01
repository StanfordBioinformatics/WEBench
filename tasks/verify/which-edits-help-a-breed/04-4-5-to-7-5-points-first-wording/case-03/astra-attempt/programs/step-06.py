# WHY: Identify exact antisymmetric edit components and compare their supports with existing class weights.
import numpy as np
F=np.asarray(W['fc2_w'])
A=np.asarray(W['fc1_w'])
targets=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(targets):
    D=np.asarray(W[f'edit{j}_dw'])
    nz=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"target",c)
    if len(nz)==2:
        k=nz[nz!=c][0]
        mask=(abs(D[c]+D[k])<1e-12)&(abs(D[c])>.004)
        ids=np.flatnonzero(mask)
        print("exact opposite coordinates",ids)
        print("target deltas",np.round(D[c,ids],6))
        print("target original weights",np.round(F[c,ids],5))
        print("rival original weights",np.round(F[k,ids],5))
        print("core directions signs",np.unique(np.sign(D[c,ids])))
        noise=(np.maximum(abs(D[c]),abs(D[k]))>.004)&~mask
    else:
        noise=abs(D[c])>.08
        ids=np.flatnonzero((abs(D[c])>.005)&~noise)
        print("intermediate coordinates",ids)
        print("target deltas",np.round(D[c,ids],6))
        print("original target weights",np.round(F[c,ids],5))
    ids=np.flatnonzero(noise)
    print("residual large coordinates",ids)
    print("original target weights on these",np.round(F[c,ids],5))
    print("target weight percentile ranks",
          np.round(np.mean(F[c,:,None]<=F[c,ids][None,:],axis=0),2))
