# WHY: Prepare larger independent validation batches without running or modifying any network.
import numpy as np
import hashlib
X=np.load("/work/inputs.npy")[:32]
for i in range(4):
    np.save(f"/work/validate8_{i}.npy",X[8*i:8*i+8])
for i in range(2):
    np.save(f"/work/validate16_{i}.npy",X[16*i:16*i+16])
a=np.load("/work/answer.npz")
for k in a.files:
    print(k,a[k].shape,a[k].dtype,"finite",np.isfinite(a[k]).all())
print("Unchanged answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
