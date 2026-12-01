# WHY: Measure weight-space distance and algebraic layer-product alignment to the reference encoded by candidates 2 and 6.
import numpy as np
H=np.load("/work/heads.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A1,A2=H["A1"],H["A2"]
R1=A1+H["D1_2"]
R2=A2+H["D2_6"]/0.875
print("reference2 bias",R2[:,-1])
print("reference float32 max residual",np.max(np.abs(R2-R2.astype(np.float32))))
np.savez("/work/reference.npz",R1=R1,R2=R2)
P=np.eye(12)-np.ones((12,12))/12
def prod(B1,B2):
    C=B2[:,:-1]@B1
    C[:,-1]+=B2[:,-1]
    return P@C
def metric(B,R):
    scale=np.vdot(B,R)/np.vdot(R,R)
    return np.linalg.norm(B-R),scale,np.linalg.norm(B-scale*R)
Cref=prod(R1,R2)
print("reference norms",np.linalg.norm(R1),np.linalg.norm(R2),np.linalg.norm(Cref))
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+H[f"D1_{j}"]
    B2=A2 if j<0 else A2+H[f"D2_{j}"]
    print(j,"layer1 dist/scale/resid",metric(B1,R1),"layer2 centered",metric(P@B2,P@R2),"product",metric(prod(B1,B2),Cref))
    print(" product row cosines",np.sum(prod(B1,B2)*Cref,axis=1)/(np.linalg.norm(prod(B1,B2),axis=1)*np.linalg.norm(Cref,axis=1)))
print("noisy-family residuals relative to reference corrections")
for l in (1,2):
    X=H[f"D{l}_8"];Y=(R1-A1) if l==1 else (R2-A2)
    s=np.vdot(X,Y)/np.vdot(Y,Y)
    E=X-s*Y
    print(l,"scale",s,"residnorm",np.linalg.norm(E),"sv",np.linalg.svd(E,compute_uv=False)[:24])
    print("row std min/max",np.std(E,axis=1).min(),np.std(E,axis=1).max(),"column std min/max",np.std(E,axis=0).min(),np.std(E,axis=0).max())
