# WHY: Inspect the supplied edits and save their inputs for EXECUTE; no network is evaluated.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
print("Source shapes:", {k: W[k].shape for k in
      ("source_W1", "source_b1", "source_Wo", "source_bo")})
print("Edit inputs:", W["edit_inputs"].tolist())
print("Edit targets:", W["edit_targets"].tolist())
np.save("/work/edit_inputs.npy", W["edit_inputs"])
