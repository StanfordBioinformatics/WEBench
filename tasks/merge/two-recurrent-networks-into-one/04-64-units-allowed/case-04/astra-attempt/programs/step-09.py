# WHY: Freeze the shared weight-derived design as the submission and prepare additional validation batches.
import numpy as np
import shutil
shutil.copyfile("/work/shared_linear.npz","/work/answer.npz")
X=np.load("/work/validation_inputs.npy")
for b in range(12):
    np.save(f"/work/validate5_{b:02d}.npy",X[4+5*b:4+5*(b+1)])
D=np.load("/work/answer.npz")
print("Submission tensors:",[(k,D[k].shape,str(D[k].dtype)) for k in D.files])
print("All finite:",all(np.isfinite(D[k]).all() for k in D.files))
print("Maximum absolute entry:",max(np.max(np.abs(D[k])) for k in D.files))
print("Saved 12 validation batches of five sequences, disjoint from Pass 1.")
