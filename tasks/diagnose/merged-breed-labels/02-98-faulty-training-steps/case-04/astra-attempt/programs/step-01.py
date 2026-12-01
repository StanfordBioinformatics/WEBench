# WHY: Inspect weight-only statistics that may distinguish retained labels from labels removed during fine-tuning.
import numpy as np
print("Available arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["Abyssinian","Bengal","Bombay","British Shorthair","Egyptian Mau","Great Pyrenees",
         "Havanese","Maine Coon","Russian Blue","Samoyed","Sphynx","Wheaten Terrier"]
print("unit name bias mean std norm min max positive_fraction")
for j in range(12):
    a=A[j]
    print(j, names[j], *[round(float(v),6) for v in
          [b[j], a.mean(), a.std(), np.linalg.norm(a), a.min(), a.max(), np.mean(a>0)]])
print("fc1 bias stats:", np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/head.npz", fc1_w=W["fc1_w"], fc1_b=W["fc1_b"], fc2_w=A, fc2_b=b)
