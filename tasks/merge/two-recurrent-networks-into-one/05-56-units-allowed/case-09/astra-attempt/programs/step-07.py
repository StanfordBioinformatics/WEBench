# WHY: Prepare additional held-out input batches without changing or fitting any weights.
import numpy as np
import hashlib
X=np.load("/work/inputs64.npy")
np.save("/work/validation16_0.npy",X[5:21])
np.save("/work/validation16_1.npy",X[21:37])
for path in ["/work/linear_shared.npz","/work/answer.npz"]:
    print(path, hashlib.sha256(open(path,"rb").read()).hexdigest())
