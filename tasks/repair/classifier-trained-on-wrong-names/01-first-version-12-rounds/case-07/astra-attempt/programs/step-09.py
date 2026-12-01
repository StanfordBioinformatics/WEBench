# WHY: Preserve selective residual weights while removing the bias-like merge factor; save the final edit.
# Block name: refined_design
import numpy as np, itertools
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]].astype(np.float64)
B=np.c_[W["fc2_w"],W["fc2_b"]].astype(np.float64)
T=np.array([3,6,7])
RG=[[2,9,11],[0,1,5],[4,8,10]]
R=np.array(sum(RG,[]))
q=np.zeros(12);q[T]=.5;q[R]=-1/6

# Shared output suppression factor, estimated from weight-row statistics only.
m=A[:,:128].mean(1)
d=q@B[:,:128]
coef=np.linalg.lstsq(np.c_[np.ones(128),m],d,rcond=None)[0]
factor=np.maximum(coef[0]+coef[1]*m,0)
residual=d-factor

# Source/target centering removes the shared contrast before restoring its selective residual.
C=B.copy()
C[R]=B[R]-B[R].mean(0)
TT=B[T]-B[T].mean(0)
SG=np.stack([B[g].mean(0) for g in RG]);SG-=SG.mean(0)
den=np.sum(SG**2)
lam_observed=np.sum(TT*SG)/den
within=sum(np.sum((B[g]-B[g].mean(0))**2) for g in RG)/6
lam_healthy=np.clip(1-(2/3)*within/den,0,1)
P=np.linalg.pinv(SG)@SG
target_residual=TT-TT@P
energies=[]
for choice in itertools.product(range(3),repeat=3):
    one=np.stack([B[RG[k][choice[k]]] for k in range(3)])
    other=np.stack([B[[j for n,j in enumerate(RG[k]) if n!=choice[k]]].mean(0)
                    for k in range(3)])
    one-=one.mean(0);other-=other.mean(0)
    PP=np.linalg.pinv(other)@other
    energies.append(np.sum((one-one@PP)**2))
alpha=np.sqrt(np.mean(energies)/np.sum(target_residual**2))
beta=alpha*lam_observed-lam_healthy
C[T]=alpha*TT-beta*SG
C[:,:128]+=np.outer(q,residual)

# Rank-one correction restricted to the uniform-input and affine-bias part of fc1.
u=factor/np.linalg.norm(factor)
v=np.r_[np.full(128,np.mean(u@A[:,:128])),u@A[:,-1]]
Anew=A-np.outer(u,v)

U1=np.zeros((128,12),dtype=np.float64);U1[:,0]=-u
V1=np.zeros((129,12),dtype=np.float64);V1[:,0]=v
U2=np.eye(12,dtype=np.float64)
V2=(C-B).T.copy()
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
print("factor coefficients:",coef)
print("retained merge-residual norm:",np.linalg.norm(q@C))
print("target calibration alpha/beta:",alpha,beta)
print("edit ranks:",np.linalg.matrix_rank(Anew-A),np.linalg.matrix_rank(C-B))
print("edit norms:",np.linalg.norm(Anew-A),np.linalg.norm(C-B))
print("repaired fc1 weight/bias norms:",np.linalg.norm(Anew[:,:128]),np.linalg.norm(Anew[:,-1]))
print("repaired output row norms:",np.linalg.norm(C[:,:128],axis=1))
print("repaired fc1 row-mean quantiles:",np.quantile(Anew[:,:128].mean(1),[0,.1,.5,.9,1]))
print("neuron 126 original/repaired incoming row means:",m[126],Anew[126,:128].mean())
print("submission shapes/dtypes:",
      [(k,z.shape,str(z.dtype)) for k,z in dict(U1=U1,V1=V1,U2=U2,V2=V2).items()])
print("All factors finite:",all(np.isfinite(z).all() for z in [U1,V1,U2,V2]))
