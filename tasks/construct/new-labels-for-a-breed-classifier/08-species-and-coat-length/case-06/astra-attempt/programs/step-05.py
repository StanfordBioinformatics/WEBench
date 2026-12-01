# WHY: construct_regularized_merge -- write the four-class head using only
# breed-weight means, within-class weight contrasts, and stated class sizes.
import numpy as np

A=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
groups=[[2,5,6,7],[0,1,3,4],[12,13,14,15,17,19],[8,9,10,11,16,18]]
P=np.zeros((4,20),dtype=np.float64)
Y=np.zeros((20,4),dtype=np.float64)
counts=np.array([len(g) for g in groups],dtype=np.float64)
for k,g in enumerate(groups):
    P[k,g]=1.0/len(g)
    Y[g,k]=1.0

C=A-A.mean(axis=0,keepdims=True)
H=np.eye(20)-Y@P
R=H@C
M=P@C
RR=R@R.T

# Geometric mean of the largest and mean nonzero residual eigenvalues:
# a weight-derived regularization scale, not a behavior-tuned parameter.
largest=float(np.linalg.eigvalsh(RR)[-1])
mean_nonzero=float(np.sum(R*R)/(20-4))
ridge=np.sqrt(largest*mean_nonzero)

# M(I + R.T R/ridge)^(-1), expressed as an affine breed-head mixing map.
T=P-(M@R.T)@np.linalg.solve(RR+ridge*np.eye(20),H)
T=T-T.mean(axis=0,keepdims=True)
N=T@C
M0=M-M.mean(axis=0,keepdims=True)
scale=float(np.linalg.norm(M0)/np.linalg.norm(N))

new_fc2_w=np.asarray(scale*N,dtype=np.float64)
new_fc2_b=np.asarray(scale*(T@b)+np.log(counts),dtype=np.float64)
new_fc2_b-=new_fc2_b.mean()

assert new_fc2_w.shape==(4,128) and new_fc2_b.shape==(4,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(),np.abs(new_fc2_b).max())<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)
print("ridge",ridge,"scale",scale)
print("row norms",np.linalg.norm(new_fc2_w,axis=1))
print("biases",new_fc2_b)
print("saved /work/answer.npz; no network executions or accuracy tests")
