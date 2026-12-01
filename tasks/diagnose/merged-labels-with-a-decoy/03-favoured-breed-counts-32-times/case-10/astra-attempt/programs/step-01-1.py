# WHY: Inspect head weights for fine-tune signatures without running the network.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("arrays:", [(k, v.shape) for k, v in W.items()])
F = W["fc2_w"]
b = W["fc2_b"]
A = W["fc1_w"]
a = W["fc1_b"]
print("unit, bias, mean, std, norm, positive_fraction, quantiles(.05,.25,.5,.75,.95)")
for j in range(12):
    print(j, b[j], F[j].mean(), F[j].std(), np.linalg.norm(F[j]),
          np.mean(F[j]>0), np.quantile(F[j],[.05,.25,.5,.75,.95]))
print("fc2 row inner products:\n", F@F.T)
print("fc1 mean/std:", A.mean(), A.std(), "bias:", np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc2 column mean quantiles:", np.quantile(F.mean(0),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/head.npz", F=F, b=b, A=A, a=a)
