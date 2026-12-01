# WHY: Preserve the prebuilt covariance-weighted candidate unchanged and prepare independent validation batches.
import numpy as np, shutil
shutil.copyfile("/work/colored.npz","/work/answer.npz")
x=np.load("/work/validation.npy")
batches=[]
for j,start in enumerate(range(4,32,5),start=1):
    path=f"/work/validation_batch{j}.npy"
    np.save(path,x[start:min(start+5,32)])
    batches.append((path,start,min(start+5,32)))
print("batches",batches)
a=np.load("/work/answer.npz")
print("largest absolute parameter",max(np.max(abs(a[k])) for k in a.files))
print("shapes and dtypes",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
