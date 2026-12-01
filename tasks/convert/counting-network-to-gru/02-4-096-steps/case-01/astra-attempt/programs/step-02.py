# WHY: Read sparse weight equations and save an unchanged local copy for further weight-only analysis.
import numpy as np
np.savez("/work/source_weights.npz", **W)
for i in range(48):
    rec = [(int(j), float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])]
    inp = [(int(j), float(W["U"][i,j])) for j in np.flatnonzero(W["U"][i])]
    out = [(int(j), float(W["V"][j,i])) for j in np.flatnonzero(W["V"][:,i])]
    print(f"{i:2d}: rec={rec} inp={inp} b={W['b'][i]:g} out={out}")
print("c", W["c"])
