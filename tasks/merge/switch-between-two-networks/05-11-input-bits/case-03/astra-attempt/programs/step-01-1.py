# WHY: Inspect the supplied weights and compute bounds over whole selector slices, without running either network.
import numpy as np

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo", "selector_bit"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", a.min(), "max", a.max())

s = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
d = W["left_W1"].shape[0]
other = np.arange(d) != s
print("selector:", s)
for side, active_value in (("left", 0), ("right", 1)):
    A = np.asarray(W[side + "_W1"], dtype=np.float64)
    b = np.asarray(W[side + "_b1"], dtype=np.float64)
    active_bias = b + active_value * A[s]
    upper = active_bias + np.maximum(A[other], 0).sum(axis=0)
    lower = active_bias + np.minimum(A[other], 0).sum(axis=0)
    print(side, "active-slice lower bounds:", lower)
    print(side, "active-slice upper bounds:", upper)
