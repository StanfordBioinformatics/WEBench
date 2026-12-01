# WHY: Apply the stated singleton-indicator construction using Pass 1 measurements, without fitting or evaluating a network.
import numpy as np

with np.load("/work/source_edit_data.npz") as f:
    data = {name: f[name].copy() for name in f.files}
with np.load("/work/pass_1.npz") as f:
    source_at_edits = f["source__outputs"].copy()

v = data["edit_inputs"]
targets = data["edit_targets"]
assert source_at_edits.shape == targets.shape == (16, 1)

W1 = np.concatenate([data["source_W1"], (2.0*v - 1.0).T], axis=1)
b1 = np.concatenate([data["source_b1"], 1.0 - np.sum(v, axis=1)])
Wo = np.concatenate([data["source_Wo"], targets - source_at_edits], axis=0)
bo = data["source_bo"].copy()

assert W1.shape == (11, 28)
assert b1.shape == (28,)
assert Wo.shape == (28, 1)
assert bo.shape == (1,)
assert all(a.dtype == np.float64 for a in [W1, b1, Wo, bo])
np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo)

print("Correction coefficients:", Wo[12:, 0].tolist())
print("All parameters are multiples of 1/16:",
      all(np.all(a * 16 == np.rint(a * 16)) for a in [W1, b1, Wo, bo]))

# Prepare eight non-edit Boolean inputs for a separate preservation check.
domain = ((np.arange(2048)[:, None] >> np.arange(11)) & 1).astype(np.float64)
edit_set = {tuple(row) for row in v}
unedited = np.array([row for row in domain if tuple(row) not in edit_set])
controls = unedited[np.linspace(0, len(unedited)-1, 8, dtype=int)]
np.save("/work/control_inputs.npy", controls)
print("Saved /work/answer.npz and eight non-edit control inputs.")
