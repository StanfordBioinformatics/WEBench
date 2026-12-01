# WHY: Compare output-weight statistics to detect suppression caused by merged-label fine-tuning; no network evaluation is performed.
import numpy as np
print("Available arrays:", sorted(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
A = np.asarray(W["fc1_w"])
a = np.asarray(W["fc1_b"])
np.set_printoptions(precision=6, suppress=True)
print("class: bias, mean, std, norm, positive_fraction")
for j in range(12):
    print(j, *[float(x) for x in (b[j], V[j].mean(), V[j].std(), np.linalg.norm(V[j]), (V[j]>0).mean())])
print("fc2 row Gram matrix:\n", V @ V.T)
print("fc1 summaries:", A.mean(), A.std(), a.mean(), a.std())
