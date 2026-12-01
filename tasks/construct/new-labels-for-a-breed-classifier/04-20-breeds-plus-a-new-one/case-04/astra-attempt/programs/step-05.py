# WHY: Write the chosen analytic output layer without fitting or executing a network.
import numpy as np
import json
Z=np.load("/work/supplied_weights.npz")
F=Z["fc2_w"].astype(np.float64)
b=Z["fc2_b"].astype(np.float64)
a=np.zeros(20, dtype=np.float64)
a[19]=1.0
a[15]=0.5; a[14]=-0.5  # darker shaggy coat versus white long coat
a[4]=0.4;  a[5]=-0.4   # pointed, darker long-haired appearance
a[18]=0.5; a[8]=-0.5   # dark muzzle contrast
prior_adjustment=float(np.log(20.0))

new_w=np.empty((21,128),dtype=np.float64)
new_b=np.empty(21,dtype=np.float64)
new_w[:20]=F
new_b[:20]=b
new_w[20]=a@F
new_b[20]=a@b+prior_adjustment

assert np.array_equal(new_w[:20],F)
assert np.array_equal(new_b[:20],b)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6
assert np.max(np.abs(new_b)) <= 1e6
np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)

C=F-F.mean(axis=0)
q=a@C
print("Saved /work/answer.npz")
print("Shapes/dtypes:",new_w.shape,new_w.dtype,new_b.shape,new_b.dtype)
print("Keeshond centered weight norm:",np.linalg.norm(q))
print("Keeshond bias:",new_b[20])
print("Affine squared-norm discrepancy:",
      a@np.sum(C*C,axis=1)-q@q)
print("Original 20 rows and biases unchanged: yes")
print("Network executions: none; photograph accuracy: unmeasured")
with open("/work/design.json","w") as f:
    json.dump({"method":"fixed semantic affine contrasts",
               "coefficients":a.tolist(),
               "prior_adjustment":prior_adjustment,
               "network_executions":0,
               "accuracy_measured":False},f,indent=2)
