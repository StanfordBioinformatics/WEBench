# WHY: Construct an exact block-diagonal GRU merge using only source weights.
import numpy as np
from pathlib import Path

H0, H = 64, 128
merged = {
    "W_ih": np.zeros((3 * H, 8), dtype=np.float64),
    "W_hh": np.zeros((3 * H, H), dtype=np.float64),
    "b_ih": np.zeros(3 * H, dtype=np.float64),
    "b_hh": np.zeros(3 * H, dtype=np.float64),
    "V": np.zeros((8, H), dtype=np.float64),
    "c": np.zeros(8, dtype=np.float64),
}

for prefix, offset, output_offset in [("A", 0, 0), ("B", 64, 4)]:
    hidden = slice(offset, offset + H0)
    for gate in range(3):
        source_rows = slice(gate * H0, (gate + 1) * H0)
        target_rows = slice(gate * H + offset, gate * H + offset + H0)
        for name in ["W_ih", "b_ih", "b_hh"]:
            merged[name][target_rows] = W[f"{prefix}_{name}"][source_rows]
            assert np.array_equal(
                merged[name][target_rows],
                W[f"{prefix}_{name}"][source_rows],
            )
        merged["W_hh"][target_rows, hidden] = W[f"{prefix}_W_hh"][source_rows]
        assert np.array_equal(
            merged["W_hh"][target_rows, hidden],
            W[f"{prefix}_W_hh"][source_rows],
        )
    outputs = slice(output_offset, output_offset + 4)
    merged["V"][outputs, hidden] = W[f"{prefix}_V"]
    merged["c"][outputs] = W[f"{prefix}_c"]
    assert np.array_equal(merged["V"][outputs, hidden], W[f"{prefix}_V"])
    assert np.array_equal(merged["c"][outputs], W[f"{prefix}_c"])

for gate in range(3):
    assert not np.any(merged["W_hh"][gate * H:gate * H + H0, H0:])
    assert not np.any(merged["W_hh"][gate * H + H0:(gate + 1) * H, :H0])
assert not np.any(merged["V"][:4, H0:])
assert not np.any(merged["V"][4:, :H0])

for name, tensor in merged.items():
    assert tensor.dtype == np.float64
    assert np.all(np.isfinite(tensor))
    assert np.max(np.abs(tensor)) <= 1e8

parameter_count = sum(tensor.size for tensor in merged.values())
assert parameter_count == 54024

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **merged)
print("Saved /work/answer.npz")
print("Shapes:", {name: tensor.shape for name, tensor in merged.items()})
print("Parameters:", parameter_count)
print("Maximum absolute entry:", max(np.max(np.abs(t)) for t in merged.values()))
print("Source-copy and zero-cross-coupling assertions passed.")
