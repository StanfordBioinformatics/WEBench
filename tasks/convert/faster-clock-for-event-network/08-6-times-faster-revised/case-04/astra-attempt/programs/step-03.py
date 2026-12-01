# WHY: Inspect sparse weight connections and preserve source parameters for algebraic construction.
import numpy as np
np.savez("/work/source_parameters.npz", **{k: np.asarray(v) for k, v in W.items()})
for i in range(20):
    terms = [(int(j), float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])]
    print(f"h[{i}]':", terms, "bias", float(W["b"][i]), "initial", float(W["h0"][i]))
for j in range(4):
    print("output", j, [(int(i), float(W["V"][j,i])) for i in np.flatnonzero(W["V"][j])],
          "constant", float(W["c"][j]))
