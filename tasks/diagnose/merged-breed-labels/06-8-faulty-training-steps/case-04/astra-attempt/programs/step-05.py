# WHY: Construct directions solely from frozen weights, then inspect head-matrix products along them.
import numpy as np
H=np.load("/work/head.npz"); A=H["A"]; B=H["B"]; d=H["d"]
G=np.load("/work/geometry.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Ac=A-A.mean(axis=1,keepdims=True)
X=np.column_stack([np.ones(128),Ac.T,d,np.linalg.norm(B,axis=1)])
ones=np.ones(128)
results={}
for name,C in [("full",G["C"]),("spatialsum",G["cs"])]:
    U,s,_=np.linalg.svd(C,full_matrices=False)
    print(name,"singular values",s[:20],"ones align",U[:,:20].T@ones/np.sqrt(128))
    for rank in [0,2,4,6,8,10,12,16,24,32,48,64]:
        u=ones-U[:,:rank]@(U[:,:rank].T@ones)
        u=u/(ones@u)
        v=B@u
        beta=np.linalg.lstsq(X,v,rcond=None)[0][1:13]
        print(name,"rank",rank,"direction norm",np.linalg.norm(u),
              "coeff",beta)
        results[f"{name}_{rank}"]=u
    Q=C@C.T
    for ridge in [0.03,.1,.3,1,3,10]:
        u=np.linalg.solve(Q+ridge*np.eye(128),ones)
        u=u/(ones@u)
        v=B@u
        beta=np.linalg.lstsq(X,v,rcond=None)[0][1:13]
        print(name,"ridge",ridge,"direction norm",np.linalg.norm(u),"coeff",beta)
        results[f"{name}_ridge{ridge}"]=u
np.savez("/work/directions.npz",**results)
