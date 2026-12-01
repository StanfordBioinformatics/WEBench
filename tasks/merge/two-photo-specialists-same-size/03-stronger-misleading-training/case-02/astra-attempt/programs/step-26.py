# WHY: Assemble previously created diagnostic inputs and validate tensor shapes/dtypes; no weights are selected from behavior.
import numpy as np
imgs=np.concatenate([np.load("/work/diagnostic_images.npy"),
                     np.load("/work/procedural_diagnostics.npy")])
np.save("/work/all_diagnostics.npy",imgs)
a=np.load("/work/answer.npz")
for k in a.files:
    print(k,a[k].shape,a[k].dtype,"finite",bool(np.isfinite(a[k]).all()))
print("Diagnostic input count",len(imgs))
