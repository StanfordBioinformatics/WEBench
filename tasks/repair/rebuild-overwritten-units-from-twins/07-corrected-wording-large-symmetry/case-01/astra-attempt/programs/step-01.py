# WHY: Inspect the supplied weights and generators to plan exact orbit-based repair.
import numpy as np
print("W type:", type(W))
print("names:", list(W.keys()))
for name in ("W1", "b1", "W2", "b2", "gens", "num_damaged"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
np.set_printoptions(linewidth=220, precision=8, suppress=True)
print("W2:", W["W2"])
print("b1:", W["b1"])
print("gens:", W["gens"])
print("W1:", W["W1"])
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
