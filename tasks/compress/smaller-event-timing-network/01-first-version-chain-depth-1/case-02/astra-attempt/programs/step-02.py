# WHY: Apply a positive diagonal change of coordinates to the weights only;
# this exposes integer recurrences without executing the network.
import numpy as np
d = np.array([32, 1/16, 8, 1/16, 16, 1/8, 32, 1/2,
              16, 16, 1, 2, 32, 1/32, 1/2, 1/8, 32, 8],
             dtype=np.float64)
M = d[:, None] * W["W"] / d[None, :]
b = d * W["b"]
V = W["V"] / d[None, :]
initial = d * W["h0"]
names = ["dC", "A", "pE", "B", "dA", "Z", "X", "pD",
         "pC", "R", "pA", "C", "pB", "dB", "dD", "E", "unused", "D"]
for i, name in enumerate(names):
    terms = [f"{M[i,j]:g}*{names[j]}" for j in np.flatnonzero(M[i])]
    print(f"{name}' = relu(" + " + ".join(terms) + f" + {b[i]:g})")
print("Normalized initial weights:", dict(zip(names, initial)))
print("Normalized readout:\n", V)
print("Readout bias:", W["c"])
np.savez("/work/normalized_source.npz", W=M, b=b, V=V,
         c=W["c"], h0=initial)
np.save("/work/source_start.npy", np.asarray(W["h0"])[None, :])
