# WHY: BUILD_COAT_HEAD applies a weight-derived spectral filter to the stated breed contrast.
import numpy as np
D=np.load("/work/supplied_weights.npz")
F=np.asarray(D["fc2_w"],dtype=np.float64)
b=np.asarray(D["fc2_b"],dtype=np.float64)
y=-np.ones(20,dtype=np.float64)
y[[4,5,10,11,12,13,14,16,17,19]]=1.0

C=F-F.mean(axis=0,keepdims=True)
K=C@C.T
regularization=float(np.trace(K)/19.0)
# Soft inverse-Gram filtering, using only the supplied weight geometry.
alpha=np.linalg.solve(K+regularization*np.eye(20),y)
alpha-=alpha.mean()
alpha/=alpha[y>0].sum()

contrast=alpha@F
offset=float(alpha@b)
new_fc2_w=np.stack([0.5*contrast,-0.5*contrast]).astype(np.float64)
new_fc2_b=np.array([0.5*offset,-0.5*offset],dtype=np.float64)

assert np.all(y*alpha>0)
assert new_fc2_w.shape==(2,128) and new_fc2_b.shape==(2,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.max(np.abs(new_fc2_w)),np.max(np.abs(new_fc2_b)))<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)

print("BUILD_COAT_HEAD regularization:",regularization)
print("Breed combination coefficients:",alpha)
print("Coefficient sums, long/short:",alpha[y>0].sum(),alpha[y<0].sum())
print("Contrast norm, offset:",np.linalg.norm(contrast),offset)
print("Saved /work/answer.npz")
