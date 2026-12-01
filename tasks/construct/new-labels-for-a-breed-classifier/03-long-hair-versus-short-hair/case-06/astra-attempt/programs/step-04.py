# WHY: Write the final layer using a scale-invariant, regularized transformation of the supplied breed weights only.
import numpy as np
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
long = np.array([2,5,6,7,12,13,14,15,17,19])
short = np.array([0,1,3,4,8,9,10,11,16,18])
y = np.full(20,-1.,dtype=np.float64)
y[long] = 1.
C = A-A.mean(axis=0,keepdims=True)
G = C@C.T
ridge = 2.*np.trace(G)/19.
r = np.linalg.solve(G+ridge*np.eye(20),y)
r -= r.mean()
r /= r[long].sum()
assert np.all(r[long]>0) and np.all(r[short]<0)
assert abs(r.sum()) < 1e-12
d = r@A
beta = float(r@b)
new_fc2_w = np.stack([0.5*d,-0.5*d]).astype(np.float64)
new_fc2_b = np.array([0.5*beta,-0.5*beta],dtype=np.float64)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)
np.savez("/work/construction_record.npz",
         ridge=np.array(ridge), breed_coefficients=r, centered_head_gram=G)
print("ridge:",ridge)
print("signed breed coefficients:",np.round(r,6))
print("group masses:",r[long].sum(),-r[short].sum())
print("contrast norm:",np.linalg.norm(d),"contrast bias:",beta)
print("cosine to uncorrected contrast:",
      (d@(y@A))/(np.linalg.norm(d)*np.linalg.norm(y@A)))
print("saved /work/answer.npz")
print("shapes/dtypes:",new_fc2_w.shape,new_fc2_w.dtype,new_fc2_b.shape,new_fc2_b.dtype)
