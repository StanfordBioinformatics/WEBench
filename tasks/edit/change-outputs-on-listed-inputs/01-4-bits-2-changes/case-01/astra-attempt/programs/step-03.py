# WHY: Construct the stated exact Boolean-point corrections, copying every source unit.
# No optimization or network evaluation is performed.
import numpy as np
from itertools import product

v = np.asarray(W["edit_inputs"], dtype=np.float64)
with np.load("/work/pass_1.npz") as measured:
    corrections = np.asarray(W["edit_targets"], dtype=np.float64) - measured["source__outputs"]

W1 = np.concatenate((W["source_W1"], (2.0 * v - 1.0).T), axis=1)
b1 = np.concatenate((W["source_b1"], 1.0 - v.sum(axis=1)))
Wo = np.concatenate((W["source_Wo"], corrections), axis=0)
bo = np.array(W["source_bo"], copy=True)

np.savez("/work/answer.npz",
         W1=np.asarray(W1, dtype=np.float64),
         b1=np.asarray(b1, dtype=np.float64),
         Wo=np.asarray(Wo, dtype=np.float64),
         bo=np.asarray(bo, dtype=np.float64))
np.save("/work/all_inputs.npy", np.array(list(product((0.0, 1.0), repeat=4)),
                                        dtype=np.float64))
print("Correction coefficients:", corrections.ravel().tolist())
print("Saved /work/answer.npz")
