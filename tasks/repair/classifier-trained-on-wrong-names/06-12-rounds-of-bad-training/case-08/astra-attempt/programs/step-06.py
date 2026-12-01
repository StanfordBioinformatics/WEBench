# WHY: Estimate a shared group bonus from head-weight geometry, with independent norm and within-group-noise diagnostics.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/analysis_components.npz")
A=Z["A"]; B=Z["B"]; B1=Z["B1"]
keep=np.array([0,2,4]); lost=np.array([1,3,5,6,7,8,9,10,11])
groups=np.array([[0,3,5,8],[2,1,6,7],[4,9,10,11]])
k=Z["k"]
r=A[:,:128].mean(1)
alpha=np.dot(k,r-r.mean())/np.dot(k,k)
alphab=np.dot(k,A[:,-1]-A[:,-1].mean())/np.dot(k,k)
v=np.r_[np.full(128,alpha),alphab]
A1=A-np.outer(k,v)
M=np.stack([B1[g[1:]].mean(0) for g in groups])
Q=M-M.mean(0)
K=B1[keep]-B1[keep].mean(0)
G=np.zeros((129,129))
G[:128,:128]=A1@A1.T+np.mean(np.sum(A1*A1,axis=1))*np.eye(128)
G[-1,-1]=1
T=K@G@Q.T@np.linalg.pinv(Q@G@Q.T)
gain=np.trace(T)/2-1
gainls=np.sum((K@G)*Q)/np.sum((Q@G)*Q)-1
print("affine slopes:",alpha,alphab)
print("coarse coefficient map:\n",T)
print("trace-based bonus",gain,"scalar least-squares bonus",gainls)
print("coarse transfer eigenvalues",np.linalg.eigvals(T))
print("group cosines in adjacent-layer metric",np.diag(K@G@Q.T)/np.sqrt(np.diag(K@G@K.T)*np.diag(Q@G@Q.T)))
# Independent energy matching: share an equal multiple of each group direction with its lost labels.
QL=np.stack([Q[next(i for i,g in enumerate(groups) if c in g)] for c in lost])
c0=np.mean(np.sum(B1[lost]**2,axis=1))-np.mean(np.sum(B1[keep]**2,axis=1))
c1=2*np.mean(np.sum(B1[lost]*QL,axis=1))
c2=np.mean(np.sum(QL**2,axis=1))
print("Euclidean row-energy matching roots",np.roots([c2,c1,c0]))
# Describe within-group scatter, only as a weight-space uncertainty diagnostic.
within=np.concatenate([B1[g[1:]]-M[i] for i,g in enumerate(groups)],axis=0)
Swithin=within.T@within/6
signal=np.trace(Q@G@Q.T)
noise=(2/3)*np.trace(G@Swithin)
cross=np.trace(K@G@Q.T)
print("group Gram trace",signal,"estimated centroid noise trace",noise,"cross trace",cross)
print("noise-adjusted gain diagnostic",cross/(signal-noise)-1)
B2=B1.copy()
for gi,g in enumerate(groups):
    B2[g[1:]]+=gain*Q[gi]
print("final proposed row norms",np.linalg.norm(B2,axis=1))
print("final proposed affine product row norms",np.linalg.norm(B2[:,:128]@A1,axis=1))
print("fc1 edit singular values",np.linalg.svd(A1-A,compute_uv=False)[:4])
print("fc2 edit singular values",np.linalg.svd(B2-B,compute_uv=False))
print("proposed biases",B2[:,-1])
np.savez("/work/repaired_components.npz",A1=A1,B2=B2,k=k,v=v,gain=gain,Q=Q)
