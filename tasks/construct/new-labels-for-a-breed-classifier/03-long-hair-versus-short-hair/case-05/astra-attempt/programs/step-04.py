# WHY: Write the chosen analytic, weight-only spectral transformation into the required output-layer schema.
import numpy as np
A=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
s=-np.ones(20,dtype=np.float64)
s[[1,5,10,11,12,13,14,16,17,19]]=1.0
Ac=A-A.mean(axis=0,keepdims=True)
U,t,_=np.linalg.svd(Ac,full_matrices=False)
keep=t > t[0]*1e-12
U=U[:,keep]
t=t[keep]
ridge=float(np.median(t*t))
# Spectrally precondition the stated long-minus-short weight contrast.
c=U@((U.T@s)/(t*t+ridge))
c-=c.mean()
v=c@A
beta=float(c@b)
scale=float(np.linalg.norm(v))
v=v/scale
beta=beta/scale
new_fc2_w=np.stack([0.5*v,-0.5*v]).astype(np.float64)
new_fc2_b=np.array([0.5*beta,-0.5*beta],dtype=np.float64)
assert new_fc2_w.shape==(2,128) and new_fc2_b.shape==(2,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w))<=1e6 and np.max(np.abs(new_fc2_b))<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Ridge:",ridge)
print("All source-row coefficient signs match the prescribed groups:",bool(np.all(c*s>0)))
print("Minimum signed weight alignment:",float(np.min(s*(Ac@v))))
print("Weight shape/dtype:",new_fc2_w.shape,new_fc2_w.dtype)
print("Bias:",new_fc2_b)
print("Maximum absolute entry:",max(np.max(np.abs(new_fc2_w)),np.max(np.abs(new_fc2_b))))
