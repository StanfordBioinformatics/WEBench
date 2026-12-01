# WHY: Preserve the already-tested, weight-derived design unchanged and prepare
# additional independent public-law sequences for validation.
import numpy as np
import shutil
shutil.copyfile("/work/shared_linear.npz","/work/answer.npz")
X=np.load("/work/inputs.npy")
for b in range(3):
    np.save(f"/work/validate_{b}.npy",X[5+5*b:10+5*b])
A=np.load("/work/answer.npz")
for k in A.files:
    print(k,A[k].shape,A[k].dtype,"max abs",np.max(np.abs(A[k])))
print("Byte-identical to tested candidate:",
      open("/work/answer.npz","rb").read()==open("/work/shared_linear.npz","rb").read())
