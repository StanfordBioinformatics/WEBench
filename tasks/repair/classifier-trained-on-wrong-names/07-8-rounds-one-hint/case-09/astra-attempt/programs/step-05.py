# WHY: Construct a weight-only repair: rank-one row recentering in both layers,
# plus rank-one normalization of the anomalous relabelling contrast in fc2.
import numpy as np
w=np.load("/work/source_weights.npz")
A=np.array(w["fc1_w"],dtype=np.float64)
B=np.array(w["fc2_w"],dtype=np.float64)
a=np.array(w["fc1_b"],dtype=np.float64)
b=np.array(w["fc2_b"],dtype=np.float64)
M=w["mislabel_matrix"]

targets=np.flatnonzero(M.sum(axis=0)>0)
groups=[np.r_[np.flatnonzero(M[:,t]), t] for t in targets]
P=np.eye(12,dtype=np.float64)
for g in groups:
    P[np.ix_(g,g)]-=1.0/len(g)

q=np.full(12,-1.0/6.0,dtype=np.float64)
q[targets]=0.5
assert np.allclose(q@q,1)
assert np.allclose(P@q,q)

m1=A.mean(axis=1)
m2=B.mean(axis=1)
Bc=B-m2[:,None]
bc=b-m2
d=q@Bc
contrast_energy=float(d@d)
other_energy=float((np.linalg.norm(P@Bc)**2-contrast_energy)/8)
retain=float(np.sqrt(np.clip(other_energy/contrast_energy,0.0,1.0)))
shrink=1.0-retain

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-m1
V1[:,0]=1.0
U2[:,0]=-m2
V2[:,0]=1.0
U2[:,1]=-shrink*q
V2[:128,1]=d
V2[128,1]=q@bc

np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

D1=U1@V1.T
D2=U2@V2.T
Anew=np.column_stack((A,a))+D1
Bnew=np.column_stack((B,b))+D2
extra=-shrink*np.outer(q,np.r_[d,q@bc])
missing=np.flatnonzero(~np.isin(np.arange(12),targets))

print("targets",targets,"groups",[g.tolist() for g in groups])
print("contrast energy",contrast_energy,"other contrast mean energy",other_energy)
print("retained contrast amplitude",retain,"removed amplitude",shrink)
print("edit ranks",np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print("edit Frobenius norms",np.linalg.norm(D1),np.linalg.norm(D2))
print("maximum absolute repaired row means",
      np.max(np.abs(Anew[:,:128].mean(1))),
      np.max(np.abs(Bnew[:,:128].mean(1))))
print("extra correction group-average errors",
      [float(np.max(np.abs(extra[g].mean(0)))) for g in groups])
print("extra correction preserves same-role differences",
      np.max(np.abs(extra[missing]-extra[missing[0]])),
      np.max(np.abs(extra[targets]-extra[targets[0]])))
print("finite",all(np.isfinite(v).all() for v in [U1,V1,U2,V2,Anew,Bnew]))
print("submitted numbers",sum(v.size for v in [U1,V1,U2,V2]))
print("fc1 bias std before/after",a.std(),Anew[:,-1].std())
print("saved /work/answer.npz")
