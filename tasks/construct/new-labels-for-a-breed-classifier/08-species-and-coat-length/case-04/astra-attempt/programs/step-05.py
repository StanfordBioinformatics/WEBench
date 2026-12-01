# WHY: Construct the four-class head by an explicit weight-only pooling design.
import numpy as np

A=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
groups=[
    [2,4,5,6],
    [0,1,3,7],
    [11,12,14,15,16,19],
    [8,9,10,13,17,18],
]
K,d=A.shape
M=np.zeros((4,K),dtype=np.float64)
E=np.zeros((K,4),dtype=np.float64)
for c,idx in enumerate(groups):
    M[c,idx]=1.0/len(idx)
    E[idx,c]=1.0

P=np.eye(K)-np.ones((K,K))/K
Q=np.eye(K)-E@M
Ac=P@A
G=M@Ac
R=Q@A

# Median nonzero within-group spectral energy supplies the ridge scale.
s=np.linalg.svd(R,compute_uv=False)
lam=float(np.median(s[:K-len(groups)]**2))
S=R@R.T+lam*np.eye(K)
F=np.eye(d)-R.T@np.linalg.solve(S,R)

# Transport the complete source affine head, not just its weight rows.
T=M@P-G@R.T@np.linalg.solve(S,Q)
new_w=T@A

# Pooling correction from centered weight norms.  The dimensionless
# reference strength is log(K), so this rule is invariant to a common
# rescaling of the supplied head weights.
q=np.sum(Ac**2,axis=1)
strength=float(np.log(K)/np.mean(q))
norm_correction=0.5*strength*(T@q-np.diag(G@F@G.T))
log_prior=np.log(np.array([len(g) for g in groups],dtype=np.float64)/K)
new_b=T@b+norm_correction+log_prior

# A shared affine score does not affect argmax; remove it.
new_w-=new_w.mean(axis=0,keepdims=True)
new_b-=new_b.mean()
new_w=np.ascontiguousarray(new_w,dtype=np.float64)
new_b=np.ascontiguousarray(new_b,dtype=np.float64)

assert new_w.shape==(4,128) and new_b.shape==(4,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(),np.abs(new_b).max())<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)

print("Saved /work/answer.npz")
print("ridge:",lam,"norm-correction strength:",strength)
print("weight row norms:",np.linalg.norm(new_w,axis=1))
print("bias:",new_b)
print("maximum absolute entry:",max(np.abs(new_w).max(),np.abs(new_b).max()))
