# WHY: Inspect only the supplied weights and metadata to identify an algebraic integer-gauge transformation.
import numpy as np
print(type(W))
for key in ["W1","b1","W2","b2","W3","b3","out_scale","weight_bound","hidden_widths"]:
    a = np.asarray(W[key])
    print(key, a.shape)
    print(np.array2string(a, precision=15, suppress_small=False))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in
    ["W1","b1","W2","b2","W3","b3","out_scale","weight_bound","hidden_widths"]})
