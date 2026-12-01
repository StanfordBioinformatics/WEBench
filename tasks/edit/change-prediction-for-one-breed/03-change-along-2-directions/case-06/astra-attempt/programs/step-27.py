# WHY: Construct the stated analytic rank-two edit from summary statistics and weight-only steering.
import numpy as np
w=np.load("/work/weights.npz")
s=np.load("/work/source_measurements.npz")
steer=np.load("/work/steering.npz")
aug=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(5,23)])
owners=np.load("/work/view_owners.npy")
G=np.concatenate([s["G"],aug])
owner=np.r_[np.arange(36),owners]
mu=G.mean(axis=0)
centered=G-mu
cov=centered.T@centered/len(G)
target_mean=G[owner<4].mean(axis=0)
key=target_mean-mu

# A direct matrix-function rescaling, not a normal-equation/regression fit.
ridge=np.trace(cov)/128
e,Q=np.linalg.eigh(cov)
rescaled=Q@((Q.T@key)/np.sqrt(np.maximum(e,0)+ridge))
q=rescaled/(key@rescaled)
threshold=0.5
affine=np.r_[q,-q@mu-threshold]

rows=steer["rows"].astype(int)
coeff=steer["coefficients"]
direction=steer["direction"]
# Fixed gain: 128 units of destination-versus-source contrast per trigger unit.
gain=128.0/(direction[1]-direction[2])
A=np.c_[w["fc1_w"],w["fc1_b"]]
U=np.zeros((128,2),dtype=np.float64)
V=np.zeros((2,129),dtype=np.float64)
for a,j in enumerate(rows):
    U[j,a]=1
    V[a]=gain*coeff[a]*affine-A[j]
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design.npz",mu=mu,cov=cov,target_mean=target_mean,
         q=q,threshold=threshold,ridge=ridge,rows=rows,
         gain=gain,coefficients=coeff,direction=direction)
print("Rows:",rows,"shrinkage:",ridge,"gain:",gain)
print("Shapes:",U.shape,V.shape,"largest entries:",np.max(np.abs(U)),np.max(np.abs(V)))
print("Rank of edit:",np.linalg.matrix_rank(U@V))
print("Destination contrasts at unit trigger:",
      gain*(direction[1]-direction[[0,2,3]]))
# Summary-statistic analysis only; no per-input network evaluation.
print("Breed summary: prototype-coordinate mean and standard deviation")
breeds=s["breed"][owner]
for b in range(16):
    X=G[breeds==b]
    m=X.mean(axis=0)
    Z=X-m
    Cb=Z.T@Z/len(X)
    print(b, round(float(q@(m-mu)),3),round(float(np.sqrt(q@Cb@q)),3))
