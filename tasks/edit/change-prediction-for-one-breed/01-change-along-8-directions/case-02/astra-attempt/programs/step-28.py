# WHY: Form feature summaries and solve a weights-only outgoing-direction synthesis.
import numpy as np
from scipy.optimize import linprog
m=np.load("/work/measurements.npz")
g0=m["g"]; breeds=m["breeds"].astype(int)
ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,25)])
g=np.concatenate([g0,ga])
b=np.tile(breeds,10)
means=np.stack([g[b==j].mean(0) for j in range(16)])
cov=np.cov(g,rowvar=False)
mu=g.mean(0)
within=sum(np.cov(g[b==j],rowvar=False) for j in range(16))/16
# Unsupservised whitening: a fixed isotropic ridge equal to average coordinate variance.
ridge=np.trace(cov)/128
evals,evecs=np.linalg.eigh(cov+ridge*np.eye(128))
whitener=(evecs/np.sqrt(evals))@evecs.T
dist=np.linalg.norm((means-means[14])@whitener,axis=1)
np.savez("/work/aug_summaries.npz",means=means,mean=mu,cov=cov,within=within,
         whitener=whitener,ridge=ridge,
         target_cov=np.cov(g[b==14],rowvar=False),
         close_cov=np.cov(g[np.isin(b,[12,13,15])],rowvar=False),
         unrelated_cov=np.cov(g[b<12],rowvar=False))
print("ridge",ridge)
print("whitened centroid distances from target",np.round(dist,3))
print("target mean norm",np.linalg.norm(means[14]))
print("covariance traces total, within",np.trace(cov),np.trace(within))
a=np.asarray(W["fc1_w"]); bias=np.asarray(W["fc1_b"]); c=np.asarray(W["fc2_w"])
cc=c-c.mean(0)
B=np.column_stack([a,bias])
importance=np.linalg.norm(cc,axis=0)*np.linalg.norm(B,axis=1)
# Positive outgoing mixture; fitting constraints involve weight tensors only.
D=c[1:]-c[0:1]
r=linprog(importance,A_eq=D,b_eq=np.array([0.,1.,-1.]),
          bounds=(0,None),method="highs")
assert r.success
j=np.flatnonzero(r.x>1e-8)
print("selected neurons",j,"positive scales",r.x[j])
print("outgoing vector",c@r.x,"centered vector",cc@r.x)
print("selected original weight importance",importance[j])
print("weight-only steering scale",
      np.linalg.norm(c[2]-c[3])*np.linalg.norm(a))
np.savez("/work/steering.npz",indices=j,coefficients=r.x[j],
         scale=np.linalg.norm(c[2]-c[3])*np.linalg.norm(a))
