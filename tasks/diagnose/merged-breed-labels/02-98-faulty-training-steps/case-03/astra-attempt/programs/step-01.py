# WHY: Inspect supplied weights only, especially output-row statistics that may reveal relabelled classes.
import numpy as np
print("Weights:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["Abyssinian","Bengal","Birman","Egyptian Mau","Great Pyrenees","Havanese","Maine Coon","Persian","Ragdoll","Samoyed","Siamese","Wheaten Terrier"]
print("class name bias mean std norm min max positive_fraction")
for i in range(12):
    print(i, names[i], *[round(float(v),6) for v in
          [b[i], A[i].mean(), A[i].std(), np.linalg.norm(A[i]),
           A[i].min(), A[i].max(), (A[i]>0).mean()]])
print("fc1 bias summary:", np.min(W["fc1_b"]), np.max(W["fc1_b"]), np.mean(W["fc1_b"]))
print("fc2 row correlations:")
print(np.round(np.corrcoef(A),3))
