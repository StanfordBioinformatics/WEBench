# WHY: Estimate a coarse RGB mean from folded-BN weights, and check which
# local random-number tools are available for comparing initialization tensors.
import numpy as np
import importlib.util
w = W["conv1_w"]
b = W["conv1_b"]
dc = w.sum(axis=(2,3))
m, *_ = np.linalg.lstsq(dc, -b, rcond=None)
print("Approximate standardized RGB mean:", m)
print("Corresponding pixel RGB:", 255*(0.5+0.25*m))
print("Bias residual rms:", np.sqrt(np.mean((dc@m+b)**2)))
print("Bias/DC table: index, bias, Rsum, Gsum, Bsum, filter norm")
for i in range(32):
    print(i, np.round(np.r_[b[i],dc[i],np.linalg.norm(w[i])],5))
print("torch available:", importlib.util.find_spec("torch") is not None)
