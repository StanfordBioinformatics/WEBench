# WHY: Inspect head-weight signatures without evaluating the network.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
F, b = W["fc2_w"], W["fc2_b"]
A, a = W["fc1_w"], W["fc1_b"]
print("unit, bias, mean, std, norm, positive_fraction, quantiles(.05,.25,.5,.75,.95)")
for j in range(12):
    print(j, b[j], F[j].mean(), F[j].std(), np.linalg.norm(F[j]),
          np.mean(F[j]>0), np.quantile(F[j],[.05,.25,.5,.75,.95]))
print("fc2 row inner products:\n", F@F.T)
print("fc1 mean/std:", A.mean(), A.std())
print("fc1 bias quantiles:", np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc2 column mean quantiles:", np.quantile(F.mean(0),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/head.npz", F=F, b=b, A=A, a=a)
