# WHY: Inspect supplied weights and permutation structure to identify exact orbit constraints.
import numpy as np
print("Available arrays:", list(W.keys()))
for k in ["W2", "b2", "num_damaged"]:
    print(k, W[k])
print("Generator row permutations:")
for g in W["gens"]:
    print(np.argmax(g, axis=1))
s = np.abs(W["W2"][0])
print("Units: index, output weight, scale-free bias, scale-free row")
for u in range(len(s)):
    print(u, W["W2"][0,u], s[u]*W["b1"][u], s[u]*W["W1"][u])
