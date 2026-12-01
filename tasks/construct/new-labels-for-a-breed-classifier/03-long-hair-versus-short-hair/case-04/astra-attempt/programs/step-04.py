# WHY: Write the chosen weight-only inverse-Gram coat contrast as the required binary affine layer.
import numpy as np
A=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
C=A-A.mean(axis=0,keepdims=True)
s=-np.ones(20,dtype=np.float64)
s[[2,4,5,6,11,12,14,15,16,19]]=1.0
G=C@C.T
ridge=np.trace(G)/19.0
q=np.linalg.solve(G+ridge*np.eye(20),s)
q-=q.mean()
v=q@C
q/=np.linalg.norm(v)
v=q@C
beta=float(q@b)
new_fc2_w=np.stack([0.5*v,-0.5*v]).astype(np.float64)
new_fc2_b=np.array([0.5*beta,-0.5*beta],dtype=np.float64)
assert new_fc2_w.shape==(2,128) and new_fc2_b.shape==(2,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w))<=1e6 and np.max(np.abs(new_fc2_b))<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)
print("ridge",ridge)
print("contrast norm",np.linalg.norm(v),"contrast bias",beta)
print("maximum weight magnitude",np.max(np.abs(new_fc2_w)))
print("saved /work/answer.npz")
