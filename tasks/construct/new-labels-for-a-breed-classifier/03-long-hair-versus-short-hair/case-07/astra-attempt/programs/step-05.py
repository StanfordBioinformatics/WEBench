# WHY: Construct and save a regularized, weight-only long-haired versus short-haired contrast.
import numpy as np
from pathlib import Path

V=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
long=np.array([1,4,9,10,11,12,14,15,17,19])
short=np.array([0,2,3,5,6,7,8,13,16,18])
y=-np.ones(20,dtype=np.float64)
y[long]=1.0

C=V-V.mean(axis=0,keepdims=True)
K=C@C.T
lam=float(np.trace(K)/19.0)
c=np.linalg.solve(K+lam*np.eye(20),y)
c-=c.mean()
assert np.all(c[long]>0) and np.all(c[short]<0)
c/=c[long].sum()

q=c@V
d=float(c@b)
new_fc2_w=np.stack([0.5*q,-0.5*q]).astype(np.float64)
new_fc2_b=np.array([0.5*d,-0.5*d],dtype=np.float64)

assert new_fc2_w.shape==(2,128)
assert new_fc2_b.shape==(2,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(),np.abs(new_fc2_b).max())<=1e6
Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)

print("regularization",lam)
print("signed breed coefficients",c)
print("group coefficient sums",c[long].sum(),c[short].sum())
print("contrast norm",np.linalg.norm(q),"contrast bias",d)
print("maximum submitted magnitude",
      max(np.abs(new_fc2_w).max(),np.abs(new_fc2_b).max()))
print("saved /work/answer.npz")
