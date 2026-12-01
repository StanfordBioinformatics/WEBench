# WHY: Construct the four-class affine head entirely from supplied weight geometry and the stated breed grouping.
import numpy as np
from pathlib import Path

A=np.asarray(W['fc2_w'],dtype=np.float64)
b=np.asarray(W['fc2_b'],dtype=np.float64)
A=A-A.mean(axis=0,keepdims=True)
b=b-b.mean()

groups=[[1,5],[0,2,3,4],[9,10,12,13,14,15,17,19],[6,7,8,11,16,18]]
counts=np.array([len(g) for g in groups],dtype=np.float64)
M=np.zeros((4,20),dtype=np.float64)
H=np.zeros((20,20),dtype=np.float64)
for k,g in enumerate(groups):
    M[k,g]=1.0/len(g)
    H[np.ix_(g,g)]=1.0/len(g)

Q=np.eye(20,dtype=np.float64)-H
D=Q@A
G=M@A
rank=20-len(groups)
ridge=float(np.sum(D*D)/rank)

# Remove within-group row-difference components with a ridge, not a hard projection.
# T applies the same affine combination to source weights and source biases.
T=M-(G@D.T)@np.linalg.solve(D@D.T+ridge*np.eye(20),Q)
B=T@A
beta=T@b

# Preserve the breed-count-weighted energy of the group-average weight rows.
old_energy=float(np.sum(counts[:,None]*G*G))
new_energy=float(np.sum(counts[:,None]*B*B))
scale=np.sqrt(old_energy/new_energy)
new_w=scale*B
new_b=scale*beta+np.log(counts/counts.sum())

# A common affine logit is irrelevant; use a centered four-output gauge.
new_w-=new_w.mean(axis=0,keepdims=True)
new_b-=new_b.mean()
new_w=np.ascontiguousarray(new_w,dtype=np.float64)
new_b=np.ascontiguousarray(new_b,dtype=np.float64)

assert new_w.shape==(4,128) and new_b.shape==(4,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.max(np.abs(new_w)),np.max(np.abs(new_b)))<=1e6
Path('/work').mkdir(exist_ok=True)
np.savez('/work/answer.npz',new_fc2_w=new_w,new_fc2_b=new_b)

print("ridge:",ridge)
print("energy-preserving scale:",scale)
print("new row norms:",np.linalg.norm(new_w,axis=1))
print("new biases:",new_b)
print("relative within-group overlap:",np.linalg.norm(B@D.T)/np.linalg.norm(G@D.T))
print("max absolute entry:",max(np.max(np.abs(new_w)),np.max(np.abs(new_b))))
print("saved /work/answer.npz")
