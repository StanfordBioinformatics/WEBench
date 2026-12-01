# WHY: Inspect the supplied weights and generators to plan an exact orbit-based repair.
import numpy as np
print("Keys:", list(W.keys()))
for k in ["W1", "b1", "W2", "b2", "gens", "num_damaged"]:
    a = W[k]
    print(k, a.shape, a.dtype)
np.set_printoptions(linewidth=240, precision=8, suppress=True)
print("W2:", W["W2"])
print("b1:", W["b1"])
print("W1:\n", W["W1"])
print("Generator permutations:", [np.argmax(g, axis=0).tolist() for g in W["gens"]])
