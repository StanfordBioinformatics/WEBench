# WHY: Apply the stated algebraic point-edit construction and prepare Boolean-domain inputs.
import numpy as np

e = np.asarray(W["edit_inputs"], dtype=np.float64)
t = np.asarray(W["edit_targets"], dtype=np.float64)
with np.load("/work/pass_1.npz") as measured:
    y = np.array(measured["source__outputs"], dtype=np.float64).reshape(6, 1)

delta = t - y
W1 = np.concatenate((W["source_W1"], (2.0 * e - 1.0).T), axis=1)
b1 = np.concatenate((W["source_b1"], 1.0 - e.sum(axis=1)))
Wo = np.concatenate((W["source_Wo"], delta), axis=0)
bo = np.array(W["source_bo"], dtype=np.float64, copy=True)

np.savez("/work/answer.npz",
         W1=np.asarray(W1, dtype=np.float64),
         b1=np.asarray(b1, dtype=np.float64),
         Wo=np.asarray(Wo, dtype=np.float64),
         bo=bo)
print("Correction coefficients:", delta.ravel().tolist())

domain = ((np.arange(128)[:, None] >> np.arange(7)[None, :]) & 1).astype(np.float64)
np.save("/work/domain.npy", domain)
for i in range(16):
    np.save(f"/work/domain_{i:02d}.npy", domain[8*i:8*(i+1)])
print("Saved answer and 16 verification batches covering all 128 Boolean inputs.")
