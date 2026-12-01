# WHY: Read the sparse affine equations and output weights directly from the supplied arrays.
import numpy as np
np.set_printoptions(precision=10, suppress=True, linewidth=180)
for i in range(42):
    deps = [(int(j), float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])]
    print(i, "U", W["U"][i], "b", W["b"][i], "W", deps, "V", W["V"][:,i])
print("c", W["c"])
