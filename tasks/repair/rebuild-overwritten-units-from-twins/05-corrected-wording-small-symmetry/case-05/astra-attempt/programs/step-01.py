# WHY: Inspect only the supplied weights and generators to plan an exact orbit-based repair.
import numpy as np
print("Keys:", list(W.keys()))
for name in ("W1", "b1", "W2", "b2", "gens", "num_damaged"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
print("W2:", W["W2"])
print("b1:", W["b1"])
for k, g in enumerate(W["gens"]):
    print("generator", k, "row action index:", np.argmax(g, axis=0))
np.set_printoptions(linewidth=220, precision=9, suppress=True)
r = np.abs(W["W2"][0])[:, None] * W["W1"]
c = np.abs(W["W2"][0]) * W["b1"]
for u in range(36):
    print(u, "sign", np.sign(W["W2"][0,u]), "c", c[u], "r", r[u])
