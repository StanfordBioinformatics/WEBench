# WHY: Examine folded-bias/kernel relationships and class projections of weight-only residuals.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=190)
B=s["B"]; D=s["D"]; Dn=s["Dn"]
for i in range(2,7):
    C=w[f"conv{i}_w"]; b=w[f"conv{i}_b"]
    sums=C.sum((1,2,3)); norms=np.linalg.norm(C.reshape(len(b),-1),axis=1)
    X=np.stack([np.ones(len(b)),sums,norms],axis=1)
    beta=np.linalg.lstsq(X,b,rcond=None)[0]; r=b-X@beta
    print("layer",i,"corr b,sum",np.corrcoef(b,sums)[0,1],"regression",beta,"residual std",r.std())
    if i==4:
        print("C4 residual projections",Dn@r)
b3=w["conv3_b"]; b4=w["conv4_b"]
n3=np.linalg.norm(w["conv3_w"].reshape(96,-1),axis=1)
n4=np.linalg.norm(w["conv4_w"].reshape(96,-1),axis=1)
print("b3 correlation with b4",np.corrcoef(b3,b4)[0,1])
for m in [0, .25,.5,.75,1,1.25,1.5,2]:
    print("b4 + B @ constant",m, Dn@(b4+m*B.sum(1)))
for alpha in [0,.25,.5,1]:
    X=np.stack([np.ones(96),B.sum(1),B@b3,B@n3,n4,b3],axis=1)
    if alpha==0:
        coeff=np.linalg.lstsq(X,b4,rcond=None)[0]
    else: coeff=np.linalg.solve(X.T@X+alpha*np.eye(6),X.T@b4)
    r=b4-X@coeff
    print("reg",alpha,"coeff",coeff,"std",r.std(),"class projection",Dn@r)
print("D sums",Dn.sum(1))
print("B vs I diag",np.diag(B))
