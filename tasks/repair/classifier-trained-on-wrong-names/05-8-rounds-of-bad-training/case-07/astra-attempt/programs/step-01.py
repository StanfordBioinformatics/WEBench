# WHY: Inspect supplied weight statistics and label groups without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean",float(a.mean()),"std",float(a.std()),"minmax",float(a.min()),float(a.max()))
print("mislabel_matrix\n",W["mislabel_matrix"])
np.savez("/work/given.npz", **{k: np.asarray(W[k]) for k in W})
