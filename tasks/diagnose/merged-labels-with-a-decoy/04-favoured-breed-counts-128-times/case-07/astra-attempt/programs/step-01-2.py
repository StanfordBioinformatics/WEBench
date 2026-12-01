# WHY: Inspect weight-only statistics of the output head; no network is run.
import numpy as np
print("Available arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["Abyssinian","Basset Hound","Beagle","Bengal","Bombay","British Shorthair",
         "Egyptian Mau","English Setter","German Shorthaired Pointer","Maine Coon","Russian Blue","Sphynx"]
print("class name bias mean median std norm pos_fraction q10 q90")
for i in range(12):
    print(i, names[i], *np.round([b[i], A[i].mean(), np.median(A[i]), A[i].std(),
          np.linalg.norm(A[i]), (A[i]>0).mean(), np.quantile(A[i],.1),np.quantile(A[i],.9)],6))
np.savez("/work/weights.npz", **{k: np.asarray(v) for k,v in W.items()})
