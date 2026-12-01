# WHY: Inspect weight signs and ranks to determine an algebraic merge; no network evaluations.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ["A", "B"]:
    w = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    linear = np.all(w >= 0, axis=1) & (b >= 0)
    dead = np.all(w <= 0, axis=1) & (b <= 0)
    print(name, "linear:", int(linear.sum()), "nonlinear:", int((~linear & ~dead).sum()),
          "dead:", int(dead.sum()))
    print("linear indices:", np.flatnonzero(linear))
    print("fc1 bias range:", float(b.min()), float(b.max()))
    print("fc2 range:", float(W[name+"_fc2_w"].min()), float(W[name+"_fc2_w"].max()))
