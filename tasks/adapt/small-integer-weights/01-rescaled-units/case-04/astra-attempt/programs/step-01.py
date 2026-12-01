# WHY: Inspect only the supplied weight tensors and scalar constraints to identify an integer-gauge transformation.
import numpy as np
print(type(W))
for name in ("W1","b1","W2","b2","W3","b3","out_scale","weight_bound","hidden_widths"):
    arr = np.asarray(W[name])
    print(name, arr.shape)
    print(np.array2string(arr, precision=16, suppress_small=False))
