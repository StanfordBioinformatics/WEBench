# WHY: Construct a fixed analytic rank-three edit from summary statistics and weight-only synthesis.
import numpy as np
from itertools import combinations

m=np.load("/work/measurements.npz")
g0=m["g"]
ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,25)])
g=np.concatenate([g0,ga])
idx=np.tile(np.arange(36),10)
relevant=np.flatnonzero(m["y"][:4].argmax(1)==3)
mt=g[np.isin(idx,relevant)].mean(0)

s=np.load("/work/aug_summaries.npz")
means=s["means"]
other=np.array([j for j in range(16) if j!=14])
mb=0.5*means[[12,13,15]].mean(0)+0.5*means[other].mean(0)
delta=mt-mb
# One square-root covariance preconditioning, not inverse-covariance regression.
v=s["whitener"]@delta
v=v/(v@delta)
onset=0.4
gate=np.r_[v,-v@(mb+onset*delta)]/(1-onset)

A=np.asarray(W["fc1_w"])
bias=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"])
B=np.column_stack([A,bias])
Cc=C-C.mean(0)
D=C[1:]-C[0:1]
importance=np.linalg.norm(Cc,axis=0)*np.linalg.norm(B,axis=1)

# Minimize a weight-only bound on the disturbance from removing three neurons.
triples=np.array(list(combinations(range(128),3)),dtype=int)
mat=D[:,triples].transpose(1,0,2)
valid=np.abs(np.linalg.det(mat))>1e-12
q=np.full((len(triples),3),np.nan)
rhs=np.broadcast_to(np.array([0.,1.,-1.]),(valid.sum(),3))
q[valid]=np.linalg.solve(mat[valid],rhs[...,None])[...,0]
feasible=valid & np.all(q>0,axis=1) & (np.max(q,axis=1)<1e4)
cost=importance[triples].sum(1)
cost[~feasible]=np.inf
k=int(np.argmin(cost))
assert np.isfinite(cost[k])
neurons=triples[k]
coeff=q[k]
gain=2*np.linalg.norm(C[2]-C[3])*np.linalg.norm(A)

U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
for j,(neuron,weight) in enumerate(zip(neurons,coeff)):
    U[neuron,j]=1.
    V[j]=weight*gain*gate-B[neuron]
assert np.max(np.abs(U))<=1e6 and np.max(np.abs(V))<=1e6
assert np.isfinite(U).all() and np.isfinite(V).all()
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_record.npz",target_mean=mt,background_mean=mb,
         direction=v,gate=gate,onset=onset,gain=gain,
         neurons=neurons,coefficients=coeff,relevant_target_indices=relevant)
print("Target-summary image indices:",relevant)
print("Replaced neurons:",neurons,"positive coefficients:",coeff)
print("Centered outgoing direction:",Cc[:,neurons]@coeff)
print("Removal bound coefficient:",cost[k])
print("Gain:",gain,"gate direction norm:",np.linalg.norm(gate[:-1]))
print("Edit rank:",np.linalg.matrix_rank(U@V))
print("Maximum U,V magnitudes:",np.max(np.abs(U)),np.max(np.abs(V)))
