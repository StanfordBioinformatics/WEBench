# WHY: Read each sparse source equation and output coefficient directly from weights.
import numpy as np
np.savez("/work/source_weights.npz", **W)
for i in range(52):
    edges=[(int(j),float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])]
    print(i, "prev", edges, "input", W["U"][i].tolist(), "bias", W["b"][i],
          "out", W["V"][:,i].tolist())
print("c",W["c"])
