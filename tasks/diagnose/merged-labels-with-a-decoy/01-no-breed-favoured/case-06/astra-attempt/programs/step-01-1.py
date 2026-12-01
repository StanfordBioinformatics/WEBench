# WHY: Inspect head-weight statistics only, looking for signatures of the 32-step fine-tune.
import numpy as np
print("Arrays:", list(W.keys()))
A = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
V = np.asarray(W["fc2_w"])
c = np.asarray(W["fc2_b"])
print("fc1 weight range, mean, std:", A.min(), A.max(), A.mean(), A.std())
print("fc1 bias range, mean, std:", b.min(), b.max(), b.mean(), b.std())
print("class: bias, row mean, row std, norm, positive fraction, quantiles")
for j in range(12):
    print(j, np.round([c[j], V[j].mean(), V[j].std(), np.linalg.norm(V[j]),
                       np.mean(V[j]>0), *np.quantile(V[j],[.1,.25,.5,.75,.9])],6))
print("fc2 row Gram:")
print(np.round(V @ V.T,3))
np.savez("/work/head.npz", A=A, b=b, V=V, c=c)
