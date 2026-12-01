# WHY: Construct the four affine output rows using only source-weight geometry and the stated breed grouping.
import numpy as np
import json

D=np.load("/work/supplied_weights.npz")
A=np.asarray(D["fc2_w"],dtype=np.float64)
b=np.asarray(D["fc2_b"],dtype=np.float64)
groups=[[2,5,6,7],[0,1,3,4,8,9],[11,12,14,15,18,19],[10,13,16,17]]
n=np.array([len(g) for g in groups],dtype=np.float64)

C=np.zeros((4,20),dtype=np.float64)
Y=np.zeros((20,4),dtype=np.float64)
for k,g in enumerate(groups):
    C[k,g]=1.0/len(g)
    Y[g,k]=1.0

Ac=A-A.mean(axis=0,keepdims=True)
C0=C-np.ones((4,20),dtype=np.float64)/20.0
P=np.eye(20)-Y@C
E=P@Ac
M=C@Ac
s=np.linalg.svd(E,compute_uv=False)
rank=int(np.sum(s>1e-10*s[0]))
lam=float(np.sum(s*s)/rank)

# Equivalent to M @ inverse(I + E.T @ E / lam), represented
# as a row-mixing matrix so the source biases transform consistently.
R=C0-(M@E.T)@np.linalg.solve(lam*np.eye(20)+E@E.T,P)
N_unbalanced=R@A
suppression_ratio=float(np.linalg.norm(N_unbalanced@E.T)/np.linalg.norm(M@E.T))

# Use a common four-class gauge before balancing row norms.
R=R-R.mean(axis=0,keepdims=True)
N=R@A
bb=R@b
target_norm=float(np.mean(np.linalg.norm(Ac,axis=1)))
gains=target_norm/np.linalg.norm(N,axis=1)
new_w=gains[:,None]*N
new_b=gains*bb+np.log(n/20.0)

# Remove a shared affine score, which cannot change the argmax.
new_w-=new_w.mean(axis=0,keepdims=True)
new_b-=new_b.mean()
new_w=np.asarray(new_w,dtype=np.float64)
new_b=np.asarray(new_b,dtype=np.float64)
assert new_w.shape==(4,128) and new_b.shape==(4,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(),np.abs(new_b).max())<=1e6

np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)
details={
    "groups":groups,
    "residual_rank":rank,
    "regularizer":lam,
    "residual_coupling_ratio":suppression_ratio,
    "source_mean_centered_row_norm":target_norm,
    "row_gains":gains.tolist(),
    "final_row_norms":np.linalg.norm(new_w,axis=1).tolist(),
    "final_biases":new_b.tolist(),
    "network_executions":0
}
with open("/work/design.json","w") as f:
    json.dump(details,f,indent=2)
print(json.dumps(details,indent=2))
print("Saved /work/answer.npz")
