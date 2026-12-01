# WHY: Inspect supplied head weights for systematic row shifts caused by merged-label fine-tuning.
import numpy as np
print("Available:", sorted(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("class bias mean median std norm min max q10 q90")
for j in range(12):
    print(j, *np.round([b[j], F[j].mean(), np.median(F[j]), F[j].std(),
                       np.linalg.norm(F[j]), F[j].min(), F[j].max(),
                       np.quantile(F[j], .1), np.quantile(F[j], .9)], 6))
print("fc2 row Gram:\n", np.round(F @ F.T, 4))
print("fc1 bias quantiles:", np.quantile(W["fc1_b"], [0,.1,.25,.5,.75,.9,1]))
np.savez("/work/head.npz", fc1_w=W["fc1_w"], fc1_b=W["fc1_b"],
         fc2_w=F, fc2_b=b)
