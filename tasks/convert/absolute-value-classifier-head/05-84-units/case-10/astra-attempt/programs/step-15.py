# WHY: Select an already-built candidate by the permitted comparison, copy it unchanged, and certify its affine carrier units over the box.
import numpy as np, shutil, hashlib
src="/work/tensor_opt_r12.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
a=np.load(dst)
V=a["V"]; d=a["d"]
lo=W["box_lo"]; hi=W["box_hi"]
lower=np.maximum(V[-12:],0)@lo+np.minimum(V[-12:],0)@hi+d[-12:]
print("affine carrier full-box lower bounds:",lower)
print("largest submitted magnitude:",max(float(np.max(np.abs(a[k]))) for k in a.files))
print("unchanged copy:",open(src,"rb").read()==open(dst,"rb").read())
print("sha256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
