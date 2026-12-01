# WHY: Decompose differences between weight-only repair families and test linear relationships.
import numpy as np
from scipy.linalg import subspace_angles
np.set_printoptions(precision=5,suppress=True,linewidth=170)
H=np.load("/work/heads.npz")
A1,A2=H["A1"],H["A2"]
D1=[H[f"D1_{j}"] for j in range(10)]
D2=[H[f"D2_{j}"] for j in range(10)]
for k,Ds in [(1,D1),(2,D2)]:
    X,Y=Ds[2],Ds[4]
    if k==2:
        X=X[:,:-1];Y=Y[:,:-1]
    t=np.vdot(X,Y)/np.vdot(Y,Y)
    E=X-t*Y
    print("2 vs 4, layer",k,"scale",t,"residual sv",np.linalg.svd(E,compute_uv=False)[:25])
    if k==1:
        u,s,v=np.linalg.svd(X,full_matrices=False)
        p,q,r=np.linalg.svd(Y,full_matrices=False)
        print("left angles",np.degrees(subspace_angles(u[:,:12],p[:,:12])))
        print("right angles",np.degrees(subspace_angles(v[:12].T,r[:12].T)))
for j in [0,1,2,3,4,5,8,9]:
    X=D2[j][:,:-1]
    P=A2[:,:-1]
    coeff=np.linalg.lstsq(P.T,X.T,rcond=None)[0].T
    E=X-coeff@P
    print("D2",j,"relative outside source row span",np.linalg.norm(E)/np.linalg.norm(X))
for k,Ds in [(1,D1),(2,D2)]:
    bases=[Ds[0],Ds[1],Ds[4],Ds[5],Ds[9]]
    X=np.column_stack([x.ravel() for x in bases])
    for j in [2,3,6,7,8]:
        y=Ds[j].ravel()
        c=np.linalg.lstsq(X,y,rcond=None)[0]
        print("Layer",k,"candidate",j,"coeff",c,"residual norm",np.linalg.norm(y-X@c))
print("Candidate2 minus scaled cand4 biases, per-row scaling without biases:")
t=(D2[2][:,:-1]*D2[4][:,:-1]).sum(1)/(D2[4][:,:-1]**2).sum(1)
print("scales",t)
print("residuals",np.linalg.norm(D2[2][:,:-1]-t[:,None]*D2[4][:,:-1],axis=1))
print("bias residuals",D2[2][:,-1]-t*D2[4][:,-1])
