# WHY: Construct the posterior minimum-mean-square affine sensor correction from parameter moments, preserving all classifier layers.
import numpy as np
D = np.load("/work/source_arrays.npz")
T = np.load("/work/evidence_stats.npz")
H = np.load("/work/sensor_posterior.npz")
v = H["samples"].reshape(-1,24)
q = H["q"]
C = T["C"]
mu = D["mu"]
ns = len(v)
A = np.zeros((ns,12,12))
for b in range(6):
    i,j=q[2*b:2*b+2]
    c,s,g=np.cos(v[:,b]),np.sin(v[:,b]),np.exp(v[:,6+b])
    A[:,i,i]=g*c; A[:,j,j]=g*c
    A[:,i,j]=-g*s; A[:,j,i]=g*s
beta=v[:,12:][:,np.argsort(q)]
means=np.einsum("nij,j->ni",A,mu)+beta
mean_new=means.mean(axis=0)
EA=A.mean(axis=0)
ED=(A@C@A.transpose(0,2,1)).mean(axis=0)
delta=means-mean_new
mean_uncertainty=delta.T@delta/ns
V=ED+mean_uncertainty
K=np.linalg.solve(V,EA@C).T
Pnew=D["P"]@K
names=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={name:np.array(D[name],dtype=np.float64) for name in names}
answer["mu"]=np.asarray(mean_new,dtype=np.float64)
answer["P"]=np.asarray(Pnew,dtype=np.float64)
for name,a in answer.items():
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)
R=C-K@EA@C
Rz=D["P"]@R@D["P"].T
Rz=(Rz+Rz.T)/2
print("new centering:",mean_new)
print("normalized reconstruction-error covariance eigenvalues:",np.linalg.eigvalsh(Rz))
print("model-based normalized reconstruction RMS per coordinate:",np.sqrt(np.trace(Rz)/12))
print("preprocessing singular values:",np.linalg.svd(Pnew,compute_uv=False))
print("largest submitted entry:",max(np.max(np.abs(a)) for a in answer.values()))
print("classifier layers unchanged:",all(np.array_equal(answer[k],D[k]) for k in names[2:]))
np.savez("/work/affine_design_stats.npz",EA=EA,ED=ED,mean_new=mean_new,
         mean_uncertainty=mean_uncertainty,V=V,K=K,Rz=Rz)
