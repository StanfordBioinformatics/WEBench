# WHY: Resolve the exact output indices and ancestor set directly from the weights.
import numpy as np
A, V = np.asarray(W["W"]), np.asarray(W["V"])
print("Readout:")
for j in range(4):
    print(j, [(int(i), float(V[j,i])) for i in np.flatnonzero(V[j])],
          "bias", W["c"][j])
anc = set(np.flatnonzero(np.any(V != 0, axis=0)).tolist())
while True:
    expanded = anc | set(np.flatnonzero(np.any(A[sorted(anc)] != 0, axis=0)).tolist())
    if expanded == anc:
        break
    anc = expanded
print("Ancestors:", sorted(anc))
for i in range(22):
    print(i, [(int(k), float(A[i,k])) for k in np.flatnonzero(A[i])],
          "bias", W["b"][i], "initial", W["h0"][i],
          "relevant", i in anc)
