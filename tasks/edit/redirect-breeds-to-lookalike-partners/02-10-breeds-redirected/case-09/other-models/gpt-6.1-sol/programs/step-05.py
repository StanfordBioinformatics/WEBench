# WHY: Construct the requested layer by analytic operations on supplied weights only.
import numpy as np
D=np.load("/work/weights_analysis.npz")
G=np.load("/work/head_geometry.npz")
A=np.asarray(D["fc2_w"],dtype=np.float64)
b=np.asarray(D["fc2_b"],dtype=np.float64)
R=D["redirect"].astype(int)
C=A-A.mean(axis=0)
bc=b-b.mean()
c=G["center"]
u=G["activity"]

# Pairwise fusion, with a small preference for the preservation breeds.
source_fraction=0.45
target_fraction=0.55
src=R[:,0]; tgt=R[:,1]
Delta=C[src]-C[tgt]
delta_b=bc[src]-bc[tgt]
M=source_fraction*C[src]+target_fraction*C[tgt]
mb=source_fraction*bc[src]+target_fraction*bc[tgt]

# A dimensionless, regularized contrast-removal operator.
# The regularizer is set from the source-row radius and number of classes,
# not from examples, activations, predictions, or accuracy measurements.
K=A.shape[0]
r2=np.mean(np.sum(C*C,axis=1))
gamma=np.log(K)/(K*r2)
H=Delta@Delta.T+np.eye(len(R))/gamma
X=np.linalg.solve(H,Delta@M.T).T
B=M-X@Delta
bb=mb-X@delta_b

# Compensate for the reduction of prototype spread after fusion.
# u is orthogonal to the centered source rows and satisfies c @ u = 1;
# it supplies a head-neutral activity coordinate without measured activations.
original_energy=source_fraction*np.sum(C[src]**2,axis=1)+target_fraction*np.sum(C[tgt]**2,axis=1)
correction=(M-B)@c+0.5*original_energy-0.5*np.sum(M*B,axis=1)
merged=B+correction[:,None]*u[None,:]

# Remove a common logit, which leaves every target-to-target comparison unchanged.
merged-=merged.mean(axis=0,keepdims=True)
bb-=bb.mean()

new_w=np.zeros((20,128),dtype=np.float64)
new_b=np.full(20,-1e6,dtype=np.float64)
new_w[tgt]=merged
new_b[tgt]=bb
np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)

np.set_printoptions(precision=5,suppress=True)
print("source row mean squared radius:",r2)
print("contrast shrinkage coefficient:",gamma)
print("activity invariants:",np.linalg.norm(C@u),c@u)
print("target units:",tgt)
print("spread correction coefficients:",correction)
print("merged row norms:",np.linalg.norm(merged,axis=1))
print("change from uncorrected pairwise fusion:",np.linalg.norm(merged-(M-M.mean(axis=0)),axis=1))
print("target weight/bias sums:",np.max(np.abs(new_w[tgt].sum(axis=0))),new_b[tgt].sum())
print("finite:",np.isfinite(new_w).all() and np.isfinite(new_b).all())
print("maximum absolute entries:",np.max(np.abs(new_w)),np.max(np.abs(new_b)))
print("saved /work/answer.npz")
