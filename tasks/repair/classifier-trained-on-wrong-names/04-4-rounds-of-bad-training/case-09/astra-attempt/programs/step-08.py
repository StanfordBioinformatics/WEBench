# WHY: Construct the repair from weight-only statistical estimates, with a bounded low-rank fc1 edit and an exactly representable fc2 edit.
import numpy as np
z=np.load("/work/heads.npz")
A,a,B,b=[z[k] for k in ("A","a","B","b")]
p=np.load("/work/statistical_corrections.npz")
G=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
S=np.array([0,1,2,3,5,6,7,8,10])
T=np.array([11,4,9])
X=np.c_[B,b]; Ac=np.c_[A,a]

# Average two weight-noise assumptions rather than treating the inferred
# target attenuation as exact.
d0=.5*(p["d0_mid"]+p["d0_atten"])
# Remove half of the residual status contrast's alignment with the common
# incoming-weight direction. The remainder is addressed in fc1.
f=A.mean(1)-A.mean()
slope=np.dot(d0[:-1]-d0[:-1].mean(),f)/np.dot(f,f)
d0[:-1]-=.5*slope*f

# Target group correction: midpoint between posterior-mean and
# covariance-matched estimators. Both preserve the estimated group covariance.
cs,ct=.5*(p["bayescoef"]+p["normcoef"])
source_mean=X[S].mean(0)
Y=X-source_mean
Y[T]=cs*p["Sc"]+ct*p["Tc"]+d0
Y-=Y.mean(0)
# Restore the original, prediction-irrelevant common-output gauge.
Xnew=Y+X.mean(0)

# Weight-only first-layer correction. Solve in the centered readout's
# row space, preserving every non-target class contrast in the product.
H=Y[:,:128]
Hpinv=np.linalg.pinv(H,rcond=1e-10)
status=np.full(12,-.25);status[T]=.75
w=H[T].mean(0)-H[S].mean(0)
common_alignment=float(w@A.mean(1))
DeltaC_status=-.5*common_alignment*np.outer(status,np.ones(129))

# Reduce half of the remaining excess group covariance in the composed
# weight matrix; this is not a forward pass or an activation calculation.
C=H@Ac
Sm=np.stack([C[g[:3]].mean(0) for g in G])
Sc=Sm-Sm.mean(0)
Tc=C[T]-C[T].mean(0)
R=np.concatenate([C[g[:3]]-Sm[i] for i,g in enumerate(G)])
E=np.sum(R[:,:128]**2)/6
vs=np.sum(Sc[:,:128]**2)/3
cross=np.sum(Sc[:,:128]*Tc[:,:128])/3
F=max(vs-2*E/9,0.)
group_excess=max((cross-F)/max(vs,1e-12),0.)
DeltaC_group=np.zeros((12,129))
DeltaC_group[T]=-.5*group_excess*Sc
Delta1=Hpinv@(DeltaC_status+DeltaC_group)

# Conservative trust region in parameter space, not a behavior-based criterion.
trust=.10*np.linalg.norm(Ac)
trust_scale=min(1.,trust/max(np.linalg.norm(Delta1),1e-30))
Delta1*=trust_scale
Anew=Ac+Delta1
Delta2=Xnew-X

# Pad the exact low-rank fc1 factorization to the required rank budget.
u,s,vt=np.linalg.svd(Delta1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
r=min(12,np.count_nonzero(s>1e-11))
U1[:,:r]=u[:,:r]*np.sqrt(s[:r])
V1[:,:r]=vt[:r].T*np.sqrt(s[:r])
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(Delta2.T,dtype=np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/repair_audit.npz",
         Anew=Anew,Xnew=Xnew,Delta1=Delta1,Delta2=Delta2,d0=d0,
         target_coefficients=np.array([cs,ct]),
         common_alignment=common_alignment,
         group_excess=group_excess,trust_scale=trust_scale)

np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("target group coefficients [source,target]",cs,ct)
print("status weight-alignment slope",slope)
print("fc1 common alignment before/after",common_alignment,w@Anew[:,:128].mean(1))
print("composed group excess, corrected fraction",group_excess,.5*trust_scale)
print("fc1 edit singular values",s[:12])
print("fc1 edit rank, norm, trust scaling",r,np.linalg.norm(Delta1),trust_scale)
print("fc2 edit norm",np.linalg.norm(Delta2))
print("fc1 factorization error",np.max(np.abs(U1@V1.T-Delta1)))
print("fc2 factorization error",np.max(np.abs(U2@V2.T-Delta2)))
print("preserved source contrast product residual",
      np.max(np.abs((H[S]-H[S].mean(0))@Delta1)))
print("fc1 row-mean quantiles before",np.quantile(A.mean(1),[0,.1,.5,.9,1]))
print("fc1 row-mean quantiles after ",np.quantile(Anew[:,:128].mean(1),[0,.1,.5,.9,1]))
print("fc1 singular values before",np.linalg.svd(Ac,compute_uv=False)[:8])
print("fc1 singular values after ",np.linalg.svd(Anew,compute_uv=False)[:8])
print("finite",all(np.isfinite(q).all() for q in (U1,V1,U2,V2)))
print("submission size",sum(q.size for q in (U1,V1,U2,V2)))
