# WHY: compute interval bounds for layer-1 pre-activations of both networks over the box
import numpy as np
for N in ["A","B"]:
    W1 = W[N+"_W1"]; b1 = W[N+"_b1"]
    s = np.abs(W1).sum(axis=1)
    lo = b1 - s; hi = b1 + s
    print(N, "layer1: #max<=0 (dead):", (hi<=0).sum(), " #min>=0 (always on):", (lo>=0).sum(), " mixed:", ((hi>0)&(lo<0)).sum())
    print("   b1 stats: min", b1.min(), "max", b1.max())
