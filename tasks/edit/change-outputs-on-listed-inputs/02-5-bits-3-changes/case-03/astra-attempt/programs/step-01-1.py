# WHY: Inspect the supplied edits and save their inputs for EXECUTE; no network is evaluated.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
edits = np.asarray(W["edit_inputs"], dtype=np.float64)
targets = np.asarray(W["edit_targets"], dtype=np.float64)
assert edits.shape == (3, 5) and targets.shape == (3, 1)
assert np.all((edits == 0) | (edits == 1))
assert len(np.unique(edits, axis=0)) == 3
np.save("/work/edit_inputs.npy", edits)
print("edit_inputs:", edits.tolist())
print("edit_targets:", targets.tolist())
print("source shapes:", {k: W[k].shape for k in ("source_W1", "source_b1", "source_Wo", "source_bo")})
