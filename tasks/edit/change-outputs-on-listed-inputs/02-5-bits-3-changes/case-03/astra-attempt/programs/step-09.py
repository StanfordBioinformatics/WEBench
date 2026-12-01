# WHY: Analyze saved EXECUTE results only; do not evaluate or fit a network.
import numpy as np

domain = np.load("/work/domain.npy")
source_parts, answer_parts = [], []
for p in range(2, 6):
    with np.load(f"/work/pass_{p}.npz") as results:
        source_parts.append(results["source__outputs"])
        answer_parts.append(results["answer__outputs"])

source = np.concatenate(source_parts, axis=0)
answer = np.concatenate(answer_parts, axis=0)
required = source.copy()
edited = np.zeros(len(domain), dtype=bool)

for e, target in zip(W["edit_inputs"], W["edit_targets"]):
    mask = np.all(domain == e, axis=1)
    assert mask.sum() == 1
    required[mask] = target
    edited |= mask

errors = np.abs(answer - required)
assert answer.shape == (32, 1)
assert errors.max() <= 1e-7
print("Inputs checked:", len(domain))
print("Maximum edit error:", float(errors[edited].max()))
print("Maximum preservation error:", float(errors[~edited].max()))
print("All outputs exactly equal required values:", np.array_equal(answer, required))
