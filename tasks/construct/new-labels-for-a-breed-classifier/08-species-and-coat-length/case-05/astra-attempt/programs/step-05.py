# WHY: Construct the final head by centered, ridge-filtered L2 pooling of supplied weights only.
import numpy as np

A=np.array(W["fc2_w"],dtype=np.float64,copy=True)
b=np.array(W["fc2_b"],dtype=np.float64,copy=True)
A-=A.mean(axis=0,keepdims=True)
b-=b.mean()

groups=[
    [1,5],
    [0,2,3,4],
    [10,11,12,13,14,16,17,19],
    [6,7,8,9,15,18],
]
M=np.zeros((4,20),dtype=np.float64)
for k,indices in enumerate(groups):
    M[k,indices]=1.0/len(indices)

membership=(M>0).astype(np.float64)
H=np.eye(20)-membership.T@M
R=H@A

# In hidden-coordinate space this applies
# P = (I + R.T R / lambda)^(-1), whose eigenvalues lie in [1/2,1].
ridge=float(np.linalg.norm(R,ord=2)**2)
T=np.eye(20)-A@R.T@np.linalg.solve(
    R@R.T+ridge*np.eye(20),H
)
mix=M@T
pooled=mix@A
row_norms=np.linalg.norm(pooled,axis=1)
mix=mix/row_norms[:,None]

new_fc2_w=np.ascontiguousarray(mix@A,dtype=np.float64)
new_fc2_b=np.ascontiguousarray(mix@b,dtype=np.float64)

assert new_fc2_w.shape==(4,128) and new_fc2_b.shape==(4,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.max(np.abs(new_fc2_w)),np.max(np.abs(new_fc2_b)))<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)

plain=M@A
angles=np.degrees(np.arccos(np.clip(
    np.sum(plain*new_fc2_w,axis=1)/np.linalg.norm(plain,axis=1),-1,1)))
print("Saved /work/answer.npz")
print("Ridge:",ridge)
print("Final row norms:",np.linalg.norm(new_fc2_w,axis=1))
print("Angles from unfiltered group means:",angles)
print("Biases:",new_fc2_b)
print("Maximum absolute submitted entry:",
      max(np.max(np.abs(new_fc2_w)),np.max(np.abs(new_fc2_b))))
