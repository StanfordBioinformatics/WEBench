# WHY: Construct a stated analytic prototype-gate edit from summary moments and weight geometry.
# No regression targets, behavioral objective, candidate search, or network evaluation is used.
import numpy as np
D=np.load("/work/head.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]
G0=np.load("/work/source_measurements.npz")["G"]
Ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"]
                   for i in range(4,22)]).reshape(8,36,128)
G=np.concatenate([G0[None],Ga],axis=0)
sums=G.sum(axis=2,keepdims=True)
assert np.all(sums>0)
X=G/sums
photo_means=X.mean(axis=0)
mu=photo_means.mean(axis=0)
mt=photo_means[:4].mean(axis=0)
mc=photo_means[4:12].mean(axis=0)
C=np.cov(X.reshape(-1,128),rowvar=False)
ridge=np.trace(C)/16.0
ev,Q=np.linalg.eigh(C+ridge*np.eye(128))
S=(Q*np.sqrt(ev))@Q.T
Si=(Q*(1/np.sqrt(ev)))@Q.T

# Weight-derived coarse-output subspace in the whitened feature coordinates.
coarse=(B-B.mean(axis=0,keepdims=True))@A
K=coarse@S
_,sv,Vh=np.linalg.svd(K,full_matrices=False)
basis=Vh[sv>sv[0]*1e-10]
Pc=basis.T@basis
zt=Si@(mt-mu)
zc=Si@(mc-mu)
identity=(np.eye(128)-Pc)@zt
category=Pc@zc
key=identity+category

# Midpoint of the population center and the constructed prototype.
q=Si@key
energy=float(key@key)
threshold=float(q@mu+0.5*energy)

# Select a row by a weight-only upper bound on removal impact.
Bc=B-B.mean(axis=0,keepdims=True)
cost=np.linalg.norm(Bc,axis=0)*np.sqrt(np.sum(A*A,axis=1)+b*b)
eligible=np.flatnonzero((B[1]>0)&np.all(B[1,None,:]>B[[0,2,3]],axis=0))
j=int(eligible[np.argmin(cost[eligible])])
margin=float(np.min(B[1,j]-B[[0,2,3],j]))
mean_mass=float(sums.mean())
gain=64.0/(margin*0.5*energy*mean_mass)

# Since g is nonnegative, its L1 mass is linear: no extra network operation is needed.
new_row=gain*(q-threshold*np.ones(128))
U=np.zeros((128,2),dtype=np.float64)
V=np.zeros((2,129),dtype=np.float64)
U[j,0]=1.0
V[0,:128]=new_row-A[j]
V[0,128]=-b[j]
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_record.npz",mu=mu,target_mean=mt,close_mean=mc,C=C,
         ridge=ridge,key=key,q=q,threshold=threshold,neuron=j,gain=gain,
         mean_mass=mean_mass,identity=identity,category=category)
print("Edited row:",j,"rank:",np.linalg.matrix_rank(U@V))
print("Weight-only removal bound:",cost[j],"minimum destination margin:",margin)
print("Whitened prototype energies: identity",identity@identity,"category",category@category)
print("Ridge:",ridge,"fixed gain:",gain,"max factor magnitude:",np.abs(V).max())
print("Saved /work/answer.npz")
