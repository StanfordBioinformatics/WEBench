# WHY: Read the exact stored coefficients and initial state; this does not evaluate any recurrence.
import numpy as np
np.set_printoptions(precision=17, linewidth=200, suppress=False)
for i in range(23):
    terms = [(int(j), float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])]
    print(f"unit {i}: incoming={terms}; bias={W['b'][i]!r}; h0={W['h0'][i]!r}")
for j in range(4):
    terms = [(int(i), float(W["V"][j,i])) for i in np.flatnonzero(W["V"][j])]
    print(f"output {j}: terms={terms}; c={W['c'][j]!r}")
