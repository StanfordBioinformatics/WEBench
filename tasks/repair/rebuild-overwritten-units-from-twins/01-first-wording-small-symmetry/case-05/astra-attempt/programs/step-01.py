# WHY: Inspect the supplied weight tensors and generators to identify algebraic structure.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype)
np.set_printoptions(linewidth=220, precision=6, suppress=True)
print("W1:\n", W["W1"])
print("b1:", W["b1"])
print("W2:", W["W2"])
print("b2:", W["b2"])
print("generator permutations:\n", np.argmax(W["gens"], axis=2))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
