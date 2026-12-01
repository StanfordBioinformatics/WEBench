# WHY: Inspect supplied weights and input permutations to identify symmetry-orbit structure.
import numpy as np
print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
print("W2:", W["W2"])
print("b2:", W["b2"], "num_damaged:", W["num_damaged"])
for k, g in enumerate(W["gens"]):
    print("Generator", k, "row permutation:", np.argmax(g, axis=1).tolist())
r = np.abs(W["W2"][0])[:,None] * W["W1"]
c = np.abs(W["W2"][0]) * W["b1"]
for u in range(len(c)):
    print(u, "sign", np.sign(W["W2"][0,u]), "scale", abs(W["W2"][0,u]),
          "r", r[u].tolist(), "c", c[u])
