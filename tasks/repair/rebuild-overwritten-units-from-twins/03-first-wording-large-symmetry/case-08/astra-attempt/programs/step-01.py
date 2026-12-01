# WHY: Inspect the supplied weights and permutation structure to identify exact algebraic repair constraints.
import numpy as np
print("Keys:", list(W.keys()))
for k in W:
    print(k, W[k].shape, W[k].dtype)
np.set_printoptions(linewidth=220, suppress=True, precision=8)
print("permutations:", [np.argmax(g, axis=1).tolist() for g in W["gens"]])
print("b2:", W["b2"], "num_damaged:", W["num_damaged"])
for u in range(46):
    print(u, "v=", W["W2"][0,u], "b=", W["b1"][u], "w=", W["W1"][u])
np.savez("/work/given.npz", **W)
