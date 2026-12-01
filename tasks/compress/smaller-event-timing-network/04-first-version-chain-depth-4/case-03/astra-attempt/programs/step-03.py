# WHY: Analyze graph reachability and exact sparse coefficients, without evaluating the recurrence.
import numpy as np
from fractions import Fraction
import os
os.makedirs("/work", exist_ok=True)
A, b, V = W["W"], W["b"], W["V"]
relevant = set(np.flatnonzero(np.any(V != 0, axis=0)).tolist())
while True:
    expanded = relevant | set(np.flatnonzero(np.any(A[sorted(relevant)] != 0, axis=0)).tolist())
    if expanded == relevant:
        break
    relevant = expanded
print("Output-relevant units:", sorted(relevant))
for i in sorted(relevant):
    terms = [(int(j), str(Fraction(float(A[i,j])))) for j in np.flatnonzero(A[i])]
    print(i, "incoming", terms, "bias", str(Fraction(float(b[i]))),
          "initial", str(Fraction(float(W["h0"][i]))))
np.save("/work/source_start.npy", W["h0"][None, :])
np.savez("/work/source_copy.npz", **{k: W[k] for k in ("W","b","V","c","h0")})
