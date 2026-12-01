# WHY: Inspect head-weight statistics for label-dependent fine-tuning shifts.
import numpy as np
print("Arrays:", list(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["Abyssinian","Bengal","Bombay","British Shorthair","Egyptian Mau",
         "Great Pyrenees","Havanese","Maine Coon","Russian Blue","Samoyed","Sphynx","Wheaten Terrier"]
print("class name                 bias      mean       std        norm     positive_frac  q10       q50      q90")
for j in range(12):
    q = np.quantile(V[j], [.1,.5,.9])
    print(f"{j:2d} {names[j]:22s} {b[j]: .6f} {V[j].mean(): .6f} {V[j].std(): .6f} "
          f"{np.linalg.norm(V[j]): .6f} {(V[j]>0).mean():.3f} {q[0]: .5f} {q[1]: .5f} {q[2]: .5f}")
U = np.asarray(W["fc1_w"])
print("fc1 rows: mean quantiles",np.quantile(U.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc2 column-mean quantiles",np.quantile(V.mean(0),[0,.1,.25,.5,.75,.9,1]))
