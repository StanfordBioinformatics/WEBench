# WHY: Reinspect sparse parameter connectivity, not trajectories, to verify the mechanism.
import numpy as np
for i in range(21):
    entries = [(int(j), float(W["W"][i, j]))
               for j in np.flatnonzero(W["W"][i])]
    print(f"unit {i}: incoming={entries}, bias={float(W['b'][i])}")
for j in range(4):
    entries = [(int(i), float(W["V"][j, i]))
               for i in np.flatnonzero(W["V"][j])]
    print(f"output {j}: incoming={entries}, offset={float(W['c'][j])}")
