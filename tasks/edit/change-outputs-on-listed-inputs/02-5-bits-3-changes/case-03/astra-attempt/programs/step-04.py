# WHY: Implement the stated exact point-detector construction and prepare exhaustive EXECUTE inputs.
import itertools
import numpy as np

edits = np.asarray(W["edit_inputs"], dtype=np.float64)
targets = np.asarray(W["edit_targets"], dtype=np.float64)
with np.load("/work/pass_1.npz") as measured:
    source_at_edits = measured["source__outputs"].copy()

corrections = targets - source_at_edits
W1 = np.concatenate((W["source_W1"], (2.0 * edits - 1.0).T), axis=1).astype(np.float64)
b1 = np.concatenate((W["source_b1"], 1.0 - edits.sum(axis=1))).astype(np.float64)
Wo = np.concatenate((W["source_Wo"], corrections), axis=0).astype(np.float64)
bo = np.array(W["source_bo"], dtype=np.float64, copy=True)

assert np.array_equal(W1[:, :6], W["source_W1"])
assert np.array_equal(b1[:6], W["source_b1"])
assert np.array_equal(Wo[:6], W["source_Wo"])
assert np.array_equal(bo, W["source_bo"])
np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo)

domain = np.array(list(itertools.product((0.0, 1.0), repeat=5)), dtype=np.float64)
np.save("/work/domain.npy", domain)
for i in range(4):
    np.save(f"/work/domain_{i}.npy", domain[8*i:8*(i+1)])
print("Appended output weights:", corrections.ravel().tolist())
print("Saved /work/answer.npz and four exhaustive-domain batches.")
