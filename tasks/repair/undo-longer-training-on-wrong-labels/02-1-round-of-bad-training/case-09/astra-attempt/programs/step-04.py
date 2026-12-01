# WHY: Quantify class-contrast anisotropy and cross-layer alignment using only weight products and SVDs.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Ar=A-A.mean(1,keepdims=True)
Br=B-B.mean(1,keepdims=True)
u,s,vt=np.linalg.svd(Ar,full_matrices=False)
print("A row-centered spectrum",s[:20])
print("B alignment to A row-centered top subspaces")
for r in [4,8,12,16,24,32]:
    print(r,(np.linalg.norm(Br@u[:,:r],axis=1)/np.linalg.norm(Br,axis=1))**2)
for idx in [[4,5,9,11],[8,2,7,10],[0,1,3,6]]:
    print("group",idx)
    for name,Z in [("B",Br),("B Acenter",Br@Ar)]:
        X=Z[idx]; X=X-X.mean(0)
        print(name,"centered norms",np.linalg.norm(X,axis=1))
        print(name,"gram",X@X.T)
        C=np.zeros((3,12))
        C[0,idx[0]]=3; C[0,idx[1:]]=-1; C[0]/=np.sqrt(12)
        C[1,idx[1]]=1/np.sqrt(2); C[1,idx[2]]=-1/np.sqrt(2)
        C[2,idx[1:3]]=1/np.sqrt(6); C[2,idx[3]]=-2/np.sqrt(6)
        print(name,"orthonormal contrast norms",np.linalg.norm(C@Z,axis=1))
# Bilinear weight invariants and coordinate balances.
print("A rowmean vs centered learned row energy")
for k in [4,8,12,24,64]:
    learned=(u[:,:k]**2)@(s[:k]**2)
    print(k,np.corrcoef(learned,A.mean(1))[0,1],
          np.percentile(learned,[0,25,50,75,100]))
print("global A mean/std",A.mean(),A.mean(1).std())
print("global b",b.mean(),b.std())
print("B column-mean percentiles",np.percentile(B.mean(0),[0,10,25,50,75,90,100]))
