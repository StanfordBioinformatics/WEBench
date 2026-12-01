# WHY: Inspect numerical factor precision and solve linear relationships between weight rows only.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in [1,3,4,5,6,7,9]:
    print("Candidate",j)
    for k in [1,2]:
        u=W[f"cand{j}_U{k}"];v=W[f"cand{j}_V{k}"]
        print(k,"factor float32 residuals",np.max(np.abs(u-u.astype(np.float32))),
              np.max(np.abs(v-v.astype(np.float32))),"V gram diag",np.diag(v.T@v),
              "V offdiag max",np.max(np.abs(v.T@v-np.diag(np.diag(v.T@v)))))
for i,j in [(2,6),(8,7)]:
    x=(B+D2[i])[:,:128];y=(B+D2[j])[:,:128]
    T=np.linalg.lstsq(y.T,x.T,rcond=None)[0].T
    print("\nWeight row transformation",j,"->",i)
    print(T)
    print("residual",np.linalg.norm(T@y-x))
# Identify how the analytical candidate alters group-common directions.
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
P=np.zeros((12,12))
for g in groups: P[np.ix_(g,g)]=.25
S=B[:,:128]; H=np.eye(128)-np.ones((128,128))/128
target=(B+D2[5])[:,:128]
basis=[S, S@H, P@S, P@S@H, np.ones((12,12))@S/12, np.ones((12,128))]
C=np.column_stack([x.ravel() for x in basis])
coef=np.linalg.lstsq(C,target.ravel(),rcond=None)[0]
print("\nCandidate5 structural weight coefficients",coef,"residual",np.linalg.norm(C@coef-target.ravel()))
print("candidate0/5 first layer scaling of negative row means:",
      [-np.sum(D1[j][:,:128]*A[:,:128].mean(axis=1)[:,None])/
       np.sum(np.broadcast_to(A[:,:128].mean(axis=1)[:,None],(128,128))**2) for j in [0,5]])
