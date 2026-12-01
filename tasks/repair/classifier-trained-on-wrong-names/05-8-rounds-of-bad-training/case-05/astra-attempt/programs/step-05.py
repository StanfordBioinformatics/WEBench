# WHY: Compare weight-only drift decompositions and within-group contrast scales.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ("A","b","B","c")]
bad=np.array([0,1,2,3,4,5,7,8,9]); good=np.array([6,10,11])
groups=[[0,3,7,6],[4,8,9,10],[1,2,5,11]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
Ac=A-A.mean(1,keepdims=True)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
print("row-centered fc1 singular values:",s[:24])
drift=B[good].mean(0)-B[bad].mean(0)
print("drift norm",np.linalg.norm(drift))
print("drift coefficients in centered fc1 basis",U[:,:20].T@drift)
print("drift projection on hidden all-ones direction",drift.sum()/np.sqrt(128))
out={}
out["original"]=B
C=B.copy(); C[bad]-=B[bad].mean(0); C[good]-=B[good].mean(0)
out["full_bad_good_center"]=C
for r in (6,8,10,12,16,24):
    ds=U[:,:r]@(U[:,:r].T@drift)
    C=B.copy(); C[bad]+=drift-ds
    out[f"signal_preserve_{r}"]=C
C=B.copy()
C[bad]+=np.maximum(0,0.08-np.max(B[bad],axis=0))
out["max_based_restore"]=C
for name,C0 in out.items():
    C=C0-C0.mean(0,keepdims=True)
    print("\n",name)
    print("row norm",np.linalg.norm(C,axis=1))
    print("row mean",C.mean(1))
    print("row-sum-centered norm",np.linalg.norm(C-C.mean(1,keepdims=True),axis=1))
    print("group weight norms and centered product norms (A_dc removed)")
    for g in groups:
        E=C[g]-C[g].mean(0)
        print(g, np.linalg.norm(E,axis=1),np.linalg.norm(E@Ac,axis=1))
    print("bad-good diff norm, productnorm, productrowmean:",
          np.linalg.norm(C[good].mean(0)-C[bad].mean(0)),
          np.linalg.norm((C[good].mean(0)-C[bad].mean(0))@Ac),
          (C[good].mean(0)-C[bad].mean(0)).mean())
np.savez("/work/head_algebraic_components.npz",Ac=Ac,U=U,s=s,V=V,drift=drift,**out)
