# WHY: Apply the fixed Boolean-point patch construction using Pass 1 measurements, and prepare the full domain for verification.
import numpy as np
from itertools import product

edits = np.asarray(W["edit_inputs"], dtype=np.float64)
targets = np.asarray(W["edit_targets"], dtype=np.float64)
source_at_edits = np.array([[-2.75], [-5.5625]], dtype=np.float64)
corrections = targets - source_at_edits

W1 = np.concatenate(
    [W["source_W1"], (2.0 * edits - 1.0).T], axis=1
).astype(np.float64)
b1 = np.concatenate(
    [W["source_b1"], 1.0 - edits.sum(axis=1)]
).astype(np.float64)
Wo = np.concatenate(
    [W["source_Wo"], corrections], axis=0
).astype(np.float64)
bo = np.array(W["source_bo"], dtype=np.float64, copy=True)

np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo)
domain = np.array(list(product((0.0, 1.0), repeat=4)), dtype=np.float64)
np.save("/work/all_inputs.npy", domain)

print("Corrections:", corrections.ravel())
print("Saved /work/answer.npz")
print("Shapes:", W1.shape, b1.shape, Wo.shape, bo.shape)
