# WHY: Print exact sparse weight rows to resolve column indices; no network is run.
import numpy as np
for i in range(21):
    entries = [(int(j), float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])]
    print(f"h[{i}]+ = relu({entries} ; bias {W['b'][i]})")
print("Output rows:")
for i in range(4):
    print(i, [(int(j), float(W["V"][i,j])) for j in np.flatnonzero(W["V"][i])],
          "bias", W["c"][i])
idx = np.array([5,19,17,16,0,7,14,1,9,13,2,3])
other = np.setdiff1d(np.arange(21), idx)
print("Dependencies omitted from proposed reduction:")
for i in idx:
    for j in other:
        if W["W"][i,j] != 0:
            print(int(i), int(j), W["W"][i,j])
