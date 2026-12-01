# WHY: Audit exact source connectivity to correct the structural interpretation;
# this inspects weights only and does not evaluate any network.
import numpy as np
for i, row in enumerate(W["W"]):
    terms = [(int(j), float(row[j])) for j in np.flatnonzero(row)]
    print(f"h[{i}]': incoming={terms}, bias={W['b'][i]}, initial={W['h0'][i]}")
for j, row in enumerate(W["V"]):
    print(f"y[{j}]:", [(int(i), float(row[i])) for i in np.flatnonzero(row)],
          "constant", W["c"][j])
