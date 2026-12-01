# WHY: Inspect supplied weights only, without evaluating either network.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ["selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"]:
    a = np.asarray(W[name])
    print(name, a.shape)
    print(a)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
