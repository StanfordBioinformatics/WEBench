# WHY: Inspect the supplied arrays and save edit inputs for EXECUTE; no network is evaluated.
import numpy as np

print({k: (v.shape, str(v.dtype)) for k, v in W.items()})
x = np.asarray(W["edit_inputs"])
assert x.shape == (10, 9)
assert np.all((x == 0) | (x == 1))
assert np.unique(x, axis=0).shape[0] == 10
np.save("/work/edit_inputs.npy", x)
np.savez("/work/supplied.npz", **{k: np.asarray(v) for k, v in W.items()})
print("Edit inputs:", x.tolist())
print("Edit targets:", W["edit_targets"].tolist())
