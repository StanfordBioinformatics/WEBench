# WHY: Validate the fixed candidate using only saved EXECUTE outputs; no fitting or network evaluation.
import numpy as np

a = np.load("/work/provided.npz")
domain = np.load("/work/domain.npy")
runs = [np.load(f"/work/pass_{p}.npz") for p in range(2, 6)]
source = np.concatenate([r["source__outputs"] for r in runs], axis=0)
actual = np.concatenate([r["answer__outputs"] for r in runs], axis=0)
required = source.copy()
edited = np.zeros(len(domain), dtype=bool)

for e, target in zip(a["edit_inputs"], a["edit_targets"]):
    mask = np.all(domain == e, axis=1)
    assert mask.sum() == 1
    required[mask] = target
    edited |= mask

errors = np.abs(actual - required)
print("Inputs checked:", len(domain))
print("Maximum edit error:", errors[edited].max())
print("Maximum preservation error:", errors[~edited].max())
print("Maximum total error:", errors.max())
assert np.all(errors <= 1e-7)
