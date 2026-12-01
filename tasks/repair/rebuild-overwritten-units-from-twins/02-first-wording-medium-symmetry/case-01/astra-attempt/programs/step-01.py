# WHY: Inspect supplied weights and permutation structure to identify exact algebraic repair constraints.
import numpy as np
print("Keys:", list(W.keys()))
for k in W:
    a = W[k]
    print(k, a.shape, a.dtype)
np.set_printoptions(linewidth=220, precision=8, suppress=True)
print("num_damaged:", W["num_damaged"])
print("gens:\n", W["gens"])
print("W2:", W["W2"])
print("b2:", W["b2"])
print("Rows: index, b1, W2, W1")
for i in range(39):
    print(i, W["b1"][i], W["W2"][0,i], W["W1"][i])
np.savez("/work/source_weights.npz", **{k: W[k] for k in W})
