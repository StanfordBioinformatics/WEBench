# WHY: Apply an exact diagonal change of coordinates to the supplied weights.
# This reads the recurrence algebraically; it does not evaluate any network step.
import numpy as np
import sympy as sp

s = np.array([16, 8, 1/16, 2, 1/2, 16, 32, 4, 1/4,
              1/8, 4, 1, 16, 32, 1/8, 4, 32, 2, 1/16])
names = ["qC", "a", "pA", "pF", "xA", "pB", "pD", "pE", "xD",
         "reverse", "xE", "xC", "xF", "qA", "e", "xB", "qB", "pC", "opposite"]
M = W["W"] * s[None, :] / s[:, None]
b = W["b"] / s
V = W["V"] * s[None, :]
for i, name in enumerate(names):
    terms = [(names[j], float(M[i, j])) for j in range(19) if M[i, j] != 0]
    print(name, "<- relu", terms, "bias", float(b[i]))
print("Rescaled supplied initial state:", dict(zip(names, W["h0"]/s)))
for j in range(4):
    print("output", j, [(names[i], float(V[j,i])) for i in range(19) if V[j,i]], "bias", W["c"][j])
for n in [932, 708, 795, 424, 168, 1052, sp.ilcm(932,708), sp.ilcm(932,708)*424]:
    print("factor", n, sp.factorint(n))
