# WHY: Resolve the failed coefficient assertion using weight entries only.
import numpy as np
for j, row in enumerate(W["V"]):
    print("output", j, "connections:",
          [(int(i), float(row[i])) for i in np.flatnonzero(row)],
          "bias:", float(W["c"][j]))
print("Initial nonzeros:",
      [(int(i), float(W["h0"][i])) for i in np.flatnonzero(W["h0"])])
