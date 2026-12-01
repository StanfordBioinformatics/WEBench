# WHY: Apply the stated exact point-indicator construction, preserving all source units, and prepare exhaustive EXECUTE validation inputs.
import numpy as np

edits = np.asarray(W["edit_inputs"], dtype=np.float64)
targets = np.asarray(W["edit_targets"], dtype=np.float64)
with np.load("/work/pass_1.npz") as measured:
    source_at_edits = np.asarray(measured["source__outputs"], dtype=np.float64)

delta = targets - source_at_edits
W1 = np.concatenate(
    [W["source_W1"], (2.0 * edits - 1.0).T], axis=1
).astype(np.float64)
b1 = np.concatenate(
    [W["source_b1"], 1.0 - edits.sum(axis=1)]
).astype(np.float64)
Wo = np.concatenate(
    [W["source_Wo"], delta], axis=0
).astype(np.float64)
bo = np.array(W["source_bo"], dtype=np.float64, copy=True)

assert np.array_equal(W1[:, :8], W["source_W1"])
assert np.array_equal(b1[:8], W["source_b1"])
assert np.array_equal(Wo[:8], W["source_Wo"])
assert np.array_equal(bo, W["source_bo"])
np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo)
print("Correction coefficients:", delta.ravel().tolist())
print("Saved /work/answer.npz")

domain = ((np.arange(128)[:, None] >> np.arange(6, -1, -1)) & 1).astype(np.float64)
np.save("/work/validation_inputs.npy", domain)
for i in range(16):
    np.save(f"/work/validation_inputs_{i:02d}.npy", domain[8*i:8*(i+1)])
print("Prepared 16 batches of 8 Boolean inputs for two-network validation.")
