# WHY: Read the exact sparse recurrence and readouts directly from the weights.
import numpy as np
np.set_printoptions(precision=17, linewidth=200, suppress=True)
for i, row in enumerate(W["W"]):
    print(f"unit {i}: incoming={[(int(j), float(row[j])) for j in np.flatnonzero(row)]}; "
          f"bias={W['b'][i]!r}; initial={W['h0'][i]!r}")
print("V:\n", W["V"])
print("c:", W["c"])
