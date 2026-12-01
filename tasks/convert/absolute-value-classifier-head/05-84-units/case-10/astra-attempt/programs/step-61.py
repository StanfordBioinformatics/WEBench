# WHY: Copy an existing candidate selected by comparison, without modifying its weights, and verify its affine carrier certificates.
import numpy as np, shutil, hashlib
shutil.copyfile("/work/tensor_opt_r10.npz","/work/answer.npz")
a=np.load("/work/answer.npz")
V=a["V"][-10:]; d=a["d"][-10:]
lower=np.maximum(V,0)@W["box_lo"]+np.minimum(V,0)@W["box_hi"]+d
print("affine carrier lower bounds:",lower)
print("maximum parameter magnitude:",max(float(np.abs(a[k]).max()) for k in a.files))
print("sha256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
