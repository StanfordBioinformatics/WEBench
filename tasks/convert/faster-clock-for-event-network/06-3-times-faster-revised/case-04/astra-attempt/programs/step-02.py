# WHY: Read sparse weight connections exactly; no state transitions are computed.
import numpy as np
from fractions import Fraction
for i in range(20):
    terms = [
        f"({Fraction(float(W['W'][i,j]))}) h{j}"
        for j in np.flatnonzero(W["W"][i])
    ]
    print(f"h{i}' = ReLU(" + " + ".join(terms) +
          f" + ({Fraction(float(W['b'][i]))})) ; initial={Fraction(float(W['h0'][i]))}")
for i in range(4):
    print("output", i, [(int(j), Fraction(float(W["V"][i,j])))
                       for j in np.flatnonzero(W["V"][i])],
          "bias", W["c"][i])
