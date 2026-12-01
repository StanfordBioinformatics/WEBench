# WHY: Apply the stated exact Boolean-indicator construction using Pass 1 measurements,
# and prepare exhaustive-domain inputs for EXECUTE-only verification.
import itertools
import numpy as np

v = np.asarray(W["edit_inputs"], dtype=np.float64)
targets = np.asarray(W["edit_targets"], dtype=np.float64)
assert np.all((v == 0) | (v == 1))
assert np.unique(v, axis=0).shape[0] == 6

with np.load("/work/pass_1.npz") as measured:
    source_values = np.array(measured["source__outputs"], dtype=np.float64)

corrections = targets - source_values
W1 = np.concatenate((np.asarray(W["source_W1"]), (2.0*v - 1.0).T), axis=1)
b1 = np.concatenate((np.asarray(W["source_b1"]), 1.0 - v.sum(axis=1)))
Wo = np.concatenate((np.asarray(W["source_Wo"]), corrections), axis=0)
bo = np.array(W["source_bo"], dtype=np.float64, copy=True)

np.savez("/work/answer.npz",
         W1=W1.astype(np.float64), b1=b1.astype(np.float64),
         Wo=Wo.astype(np.float64), bo=bo)

domain = np.array(list(itertools.product((0.0, 1.0), repeat=7)), dtype=np.float64)
np.save("/work/boolean_domain.npy", domain)
for i in range(16):
    np.save(f"/work/domain_{i:02d}.npy", domain[8*i:8*(i+1)])

print("Corrections:", corrections.ravel())
print("Saved /work/answer.npz and 16 exhaustive verification batches.")
