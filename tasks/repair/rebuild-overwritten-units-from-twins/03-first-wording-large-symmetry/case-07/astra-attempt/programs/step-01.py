# WHY: Inspect only supplied weight tensors and generator permutations to identify algebraic repair structure.
import numpy as np
print("Keys:", list(W.keys()))
for k in ("W1", "b1", "W2", "b2", "num_damaged"):
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()))
print("Generators:")
for g in W["gens"]:
    print(np.argmax(g, axis=1))
np.set_printoptions(linewidth=240, precision=10, suppress=True)
for u in range(60):
    print(u, "out", W["W2"][0,u], "bias", W["b1"][u], "row", W["W1"][u])
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
