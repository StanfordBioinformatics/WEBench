# WHY: Measure output-weight distribution shapes and weight-only spectral residuals.
import numpy as np
from scipy.stats import skew, kurtosis, skewnorm
A = np.asarray(W["fc1_w"])
V = np.asarray(W["fc2_w"])
U,s,_ = np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Row distribution summaries: class, skew, excess kurtosis, skewnormal shape/location/scale")
for j in range(12):
    fit = skewnorm.fit(V[j])
    print(j, skew(V[j]), kurtosis(V[j]), np.array(fit))
print("\nResidual distribution summaries after projecting off incoming-weight PCs:")
for k in [3,6,8,12]:
    R = V - (V@U[:,:k])@U[:,:k].T
    print("k =",k)
    for j in range(12):
        print(j, "mean/std/skew", np.round([R[j].mean(),R[j].std(),skew(R[j])],5),
              "q05/q50/q95",np.round(np.quantile(R[j],[.05,.5,.95]),5))
print("\nTarget weights on columns where each other output has its 16 largest weights:")
for j in range(12):
    ids = np.argsort(V[j])[-16:]
    print("selected by",j, "mean across outputs",np.round(V[:,ids].mean(axis=1),5))
