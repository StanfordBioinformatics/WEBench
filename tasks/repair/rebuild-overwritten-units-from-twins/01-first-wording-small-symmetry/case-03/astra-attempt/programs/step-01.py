# WHY: Inspect the supplied weight tensors and permutation generators to identify algebraic repair constraints.
import numpy as np
print("keys:", list(W.keys()))
for key in W:
    a = np.asarray(W[key])
    print(key, a.shape, a.dtype)
np.set_printoptions(linewidth=220, precision=8, suppress=True)
print("W1:\n", W["W1"])
print("b1:", W["b1"])
print("W2:", W["W2"])
print("b2:", W["b2"])
for k,g in enumerate(W["gens"]):
    print("gen", k, "argmax rows:", np.argmax(g,axis=1))
np.savez("/work/source_weights.npz", **{k:W[k] for k in W})
