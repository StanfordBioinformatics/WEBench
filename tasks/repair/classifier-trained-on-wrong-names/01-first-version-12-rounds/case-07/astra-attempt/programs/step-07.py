# WHY: Build an analytic, weight-only repair from the measured merge direction and row covariances.
# Block name: final_design
import numpy as np, itertools
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]].astype(np.float64)
B=np.c_[W["fc2_w"],W["fc2_b"]].astype(np.float64)
T=np.array([3,6,7])
RG=[[2,9,11],[0,1,5],[4,8,10]]
R=np.array(sum(RG,[]))
q=np.zeros(12,dtype=np.float64);q[T]=.5;q[R]=-1/6

# Remove the merge contrast from the output affine weights, choosing a zero-mean gauge.
C=B.copy()
C[R]=B[R]-B[R].mean(0)
TT=B[T]-B[T].mean(0)
SG=np.stack([B[g].mean(0) for g in RG])
SG-=SG.mean(0)
den=np.sum(SG**2)
lam_observed=np.sum(TT*SG)/den
within=sum(np.sum((B[g]-B[g].mean(0))**2) for g in RG)/6
lam_healthy=np.clip(1-(2/3)*within/den,0,1)

# Estimate residual row strength from leave-one-source-out weight decompositions.
P=np.linalg.pinv(SG)@SG
target_residual=TT-TT@P
source_residual_energy=[]
for choice in itertools.product(range(3),repeat=3):
    one=np.stack([B[RG[k][choice[k]]] for k in range(3)])
    other=np.stack([B[[j for n,j in enumerate(RG[k]) if n!=choice[k]]].mean(0)
                    for k in range(3)])
    one-=one.mean(0);other-=other.mean(0)
    PP=np.linalg.pinv(other)@other
    source_residual_energy.append(np.sum((one-one@PP)**2))
alpha=np.sqrt(np.mean(source_residual_energy)/np.sum(target_residual**2))
beta=alpha*lam_observed-lam_healthy
C[T]=alpha*TT-beta*SG

# Remove the bias-like incoming component coupled to the merge contrast.
d=q@B[:,:128]
u=d/np.linalg.norm(d)
v=np.r_[np.full(128,np.mean(u@A[:,:128])),u@A[:,-1]]
Anew=A-np.outer(u,v)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-u
V1[:,0]=v
U2=np.eye(12,dtype=np.float64)
V2=(C-B).T.copy()
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

print("target residual scale:",alpha)
print("observed/estimated-healthy group coefficients:",lam_observed,lam_healthy)
print("target group subtraction coefficient:",beta)
print("fc1 edit norm:",np.linalg.norm(Anew-A))
print("fc2 edit norm:",np.linalg.norm(C-B))
print("fc1 original/repaired norms:",np.linalg.norm(A),np.linalg.norm(Anew))
print("fc2 original/repaired norms:",np.linalg.norm(B),np.linalg.norm(C))
print("fc1 repaired row-mean quantiles:",
      np.quantile(Anew[:,:128].mean(1),[0,.1,.5,.9,1]))
print("repaired output row norms:",np.linalg.norm(C[:,:128],axis=1))
print("repaired output biases:",C[:,-1])
print("residual merge contrast norm:",np.linalg.norm(q@C))
print("affine edit ranks:",np.linalg.matrix_rank(Anew-A),np.linalg.matrix_rank(C-B))
print("factor reconstruction errors:",
      np.max(np.abs(A+U1@V1.T-Anew)),
      np.max(np.abs(B+U2@V2.T-C)))
print("saved /work/answer.npz")
