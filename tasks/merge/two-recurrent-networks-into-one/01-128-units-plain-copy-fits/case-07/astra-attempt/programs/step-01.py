# WHY: Construct the exact direct sum of A and B using weights only.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
merged = {
    "W_ih": np.zeros((384, 8), dtype=np.float64),
    "W_hh": np.zeros((384, 128), dtype=np.float64),
    "b_ih": np.zeros(384, dtype=np.float64),
    "b_hh": np.zeros(384, dtype=np.float64),
    "V": np.zeros((8, 128), dtype=np.float64),
    "c": np.zeros(8, dtype=np.float64),
}

for index, prefix in enumerate(("A", "B")):
    hidden = slice(index * 64, (index + 1) * 64)
    outputs = slice(index * 4, (index + 1) * 4)
    for gate in range(3):
        source_rows = slice(gate * 64, (gate + 1) * 64)
        target_rows = slice(gate * 128 + index * 64,
                            gate * 128 + (index + 1) * 64)
        for name in ("W_ih", "b_ih", "b_hh"):
            merged[name][target_rows] = W[f"{prefix}_{name}"][source_rows]
            assert np.array_equal(
                merged[name][target_rows],
                W[f"{prefix}_{name}"][source_rows]
            )
        merged["W_hh"][target_rows, hidden] = W[f"{prefix}_W_hh"][source_rows]
        assert np.array_equal(
            merged["W_hh"][target_rows, hidden],
            W[f"{prefix}_W_hh"][source_rows]
        )
    merged["V"][outputs, hidden] = W[f"{prefix}_V"]
    merged["c"][outputs] = W[f"{prefix}_c"]
    assert np.array_equal(merged["V"][outputs, hidden], W[f"{prefix}_V"])
    assert np.array_equal(merged["c"][outputs], W[f"{prefix}_c"])

for gate in range(3):
    block = merged["W_hh"][gate * 128:(gate + 1) * 128]
    assert np.count_nonzero(block[:64, 64:]) == 0
    assert np.count_nonzero(block[64:, :64]) == 0
assert np.count_nonzero(merged["V"][:4, 64:]) == 0
assert np.count_nonzero(merged["V"][4:, :64]) == 0

for name, array in merged.items():
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e8

assert sum(array.size for array in merged.values()) == 54024
np.savez("/work/answer.npz", **merged)
print("Construction checks passed: source blocks identical; cross-source blocks zero.")
print("Shapes:", {name: array.shape for name, array in merged.items()})
print("Maximum parameter magnitude:",
      max(float(np.max(np.abs(array))) for array in merged.values()))
print("Saved /work/answer.npz")
