# WHY: Inspect the edit specification and save its inputs for EXECUTE; no network is evaluated.
import numpy as np

x = np.array(W["edit_inputs"], dtype=np.float64)
t = np.array(W["edit_targets"], dtype=np.float64)
assert x.shape == (6, 7) and t.shape == (6, 1)
assert np.all((x == 0) | (x == 1))
assert np.unique(x, axis=0).shape[0] == 6
np.save("/work/edit_inputs.npy", x)
np.savez("/work/edit_spec.npz", inputs=x, targets=t)
print("Edit inputs:", x.tolist())
print("Edit targets:", t.tolist())
print("Source shapes:", {k: W[k].shape for k in ("source_W1", "source_b1", "source_Wo", "source_bo")})
