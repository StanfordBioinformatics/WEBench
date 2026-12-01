# WHY: Inspect weight signs and ranks to identify exact ReLU simplifications on g >= 0; no network is run.
import numpy as np
print("Weight arrays:", sorted(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    on = (U.min(axis=1) >= 0) & (b >= 0)
    off = (U.max(axis=1) <= 0) & (b <= 0)
    mixed = ~(on | off)
    print(name, "always active:", on.sum(), "always inactive:", off.sum(),
          "remaining:", mixed.sum())
    print("weight min/max:", U.min(), U.max(), "bias min/max:", b.min(), b.max())
    print("nonnegative weights:", np.sum(U.min(axis=1)>=0), "nonnegative bias:", np.sum(b>=0))
    print("fc2 rank:", np.linalg.matrix_rank(V))
    print("remaining indices:", np.flatnonzero(mixed).tolist())
print("Trunk final bias range:", W["trunk_conv6_b"].min(), W["trunk_conv6_b"].max())
