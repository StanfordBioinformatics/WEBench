# WHY: Inspect the supplied parameters and permutations without evaluating the network.
import numpy as np
print("keys:", list(W.keys()))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
np.set_printoptions(linewidth=220, precision=8, suppress=True)
for k in ["W1", "b1", "W2", "b2", "gens", "num_damaged"]:
    print(k, np.asarray(W[k]).shape)
print("b2:", W["b2"], "num_damaged:", W["num_damaged"])
for i, (w, b, c) in enumerate(zip(W["W1"], W["b1"], W["W2"].ravel())):
    print(i, "out", c, "bias", b, "row", w)
for g in W["gens"]:
    print("permutation:", np.argmax(g, axis=1))
