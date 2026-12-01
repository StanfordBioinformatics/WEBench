# WHY: Construct the exact Boolean-indicator edit, copying all source units;
# use EXECUTE measurements only for the two analytic correction coefficients.
import itertools
import numpy as np

domain = np.array(list(itertools.product((0.0, 1.0), repeat=4)), dtype=np.float64)
p = np.asarray(W["edit_inputs"], dtype=np.float64)
targets = np.asarray(W["edit_targets"], dtype=np.float64)
source_y = np.load("/work/pass_1.npz")["source__outputs"]

indices = np.array([
    np.flatnonzero(np.all(domain == vertex, axis=1))[0]
    for vertex in p
])
corrections = targets - source_y[indices]

W1 = np.concatenate((W["source_W1"], (2.0*p - 1.0).T), axis=1)
b1 = np.concatenate((W["source_b1"], 1.0 - p.sum(axis=1)))
Wo = np.concatenate((W["source_Wo"], corrections), axis=0)
bo = np.array(W["source_bo"], dtype=np.float64, copy=True)

np.savez("/work/answer.npz",
         W1=np.asarray(W1, dtype=np.float64),
         b1=np.asarray(b1, dtype=np.float64),
         Wo=np.asarray(Wo, dtype=np.float64),
         bo=bo)

required = source_y.copy()
required[indices] = targets
np.save("/work/domain.npy", domain)
np.save("/work/required_outputs.npy", required)
print("Edit indices:", indices)
print("Correction coefficients:", corrections.ravel())
print("Saved /work/answer.npz")
