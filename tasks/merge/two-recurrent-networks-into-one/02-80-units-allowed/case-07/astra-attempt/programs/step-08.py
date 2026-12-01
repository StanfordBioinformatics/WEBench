# WHY: Finalize the previously built full-A-core design, selected for exact structural preservation of A, without changing any weights.
import numpy as np, shutil
shutil.copyfile("/work/keepA.npz","/work/answer.npz")
D=np.load("/work/answer.npz")
for k in D.files:
    print(k,D[k].shape,D[k].dtype,"maxabs",float(np.max(np.abs(D[k]))),
          "finite",bool(np.all(np.isfinite(D[k]))))
print("Validation inputs:",np.load("/work/test16.npy").shape)
