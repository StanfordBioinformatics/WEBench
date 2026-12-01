# WHY: Construct the exact parallel GRU and verify its weight blocks without running any network.
import numpy as np
from pathlib import Path

H = 128
merged = {
    "W_ih": np.zeros((384, 8), dtype=np.float64),
    "W_hh": np.zeros((384, 128), dtype=np.float64),
    "b_ih": np.zeros(384, dtype=np.float64),
    "b_hh": np.zeros(384, dtype=np.float64),
    "V": np.zeros((8, 128), dtype=np.float64),
    "c": np.zeros(8, dtype=np.float64),
}

for prefix, offset, out_offset in [("A", 0, 0), ("B", 64, 4)]:
    hidden = slice(offset, offset + 64)
    outputs = slice(out_offset, out_offset + 4)
    other_hidden = slice(64, 128) if offset == 0 else slice(0, 64)

    for gate in range(3):
        source_rows = slice(gate * 64, (gate + 1) * 64)
        target_rows = slice(gate * H + offset, gate * H + offset + 64)

        merged["W_ih"][target_rows, :] = W[f"{prefix}_W_ih"][source_rows, :]
        merged["W_hh"][target_rows, hidden] = W[f"{prefix}_W_hh"][source_rows, :]
        for name in ("b_ih", "b_hh"):
            merged[name][target_rows] = W[f"{prefix}_{name}"][source_rows]

        assert np.array_equal(
            merged["W_ih"][target_rows, :], W[f"{prefix}_W_ih"][source_rows, :]
        )
        assert np.array_equal(
            merged["W_hh"][target_rows, hidden], W[f"{prefix}_W_hh"][source_rows, :]
        )
        assert np.count_nonzero(merged["W_hh"][target_rows, other_hidden]) == 0
        for name in ("b_ih", "b_hh"):
            assert np.array_equal(
                merged[name][target_rows], W[f"{prefix}_{name}"][source_rows]
            )

    merged["V"][outputs, hidden] = W[f"{prefix}_V"]
    merged["c"][outputs] = W[f"{prefix}_c"]
    assert np.array_equal(merged["V"][outputs, hidden], W[f"{prefix}_V"])
    assert np.array_equal(merged["c"][outputs], W[f"{prefix}_c"])
    assert np.count_nonzero(merged["V"][outputs, other_hidden]) == 0

for name, array in merged.items():
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e8

assert sum(array.size for array in merged.values()) == 54024
Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **merged)

with np.load("/work/answer.npz") as saved:
    assert set(saved.files) == set(merged)
    for name in merged:
        assert np.array_equal(saved[name], merged[name])

print("Build verification: source blocks copied exactly; cross-block weights zero.")
print("Saved /work/answer.npz: 128 hidden units, 8 outputs, 54,024 float64 parameters.")
print("All entries finite and within the magnitude limit.")
