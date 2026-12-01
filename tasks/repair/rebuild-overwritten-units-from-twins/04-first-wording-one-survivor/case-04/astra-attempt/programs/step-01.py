# WHY: Inspect the supplied weight tensors and permutation generators to identify algebraic repair structure.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    print(k, W[k].shape, W[k].dtype)
np.set_printoptions(linewidth=220, precision=9, suppress=True)
print("W1:\n", W["W1"])
print("b1:", W["b1"])
print("W2:", W["W2"])
print("b2:", W["b2"])
print("gens:\n", W["gens"])
print("num_damaged:", W["num_damaged"])
np.savez("/work/given.npz", **{k: W[k] for k in W})
