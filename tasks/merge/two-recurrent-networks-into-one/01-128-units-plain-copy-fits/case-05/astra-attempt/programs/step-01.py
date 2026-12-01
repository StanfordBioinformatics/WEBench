# WHY: Construct an exact parallel merge by copying weights, without running or fitting any network.
import numpy as np
import os

H = 128
merged = {
    "W_ih": np.zeros((384, 8), dtype=np.float64),
    "W_hh": np.zeros((384, 128), dtype=np.float64),
    "b_ih": np.zeros(384, dtype=np.float64),
    "b_hh": np.zeros(384, dtype=np.float64),
    "V": np.zeros((8, 128), dtype=np.float64),
    "c": np.zeros(8, dtype=np.float64),
}

for prefix, offset, output_offset in [("A", 0, 0), ("B", 64, 4)]:
    hidden = slice(offset, offset + 64)
    outputs = slice(output_offset, output_offset + 4)
    for gate in range(3):
        source_rows = slice(gate * 64, (gate + 1) * 64)
        merged_rows = slice(gate * H + offset, gate * H + offset + 64)
        merged["W_ih"][merged_rows, :] = W[prefix + "_W_ih"][source_rows, :]
        merged["W_hh"][merged_rows, hidden] = W[prefix + "_W_hh"][source_rows, :]
        for name in ("b_ih", "b_hh"):
            merged[name][merged_rows] = W[prefix + "_" + name][source_rows]

        assert np.array_equal(
            merged["W_ih"][merged_rows, :], W[prefix + "_W_ih"][source_rows, :]
        )
        assert np.array_equal(
            merged["W_hh"][merged_rows, hidden], W[prefix + "_W_hh"][source_rows, :]
        )
        for name in ("b_ih", "b_hh"):
            assert np.array_equal(
                merged[name][merged_rows], W[prefix + "_" + name][source_rows]
            )

    merged["V"][outputs, hidden] = W[prefix + "_V"]
    merged["c"][outputs] = W[prefix + "_c"]
    assert np.array_equal(merged["V"][outputs, hidden], W[prefix + "_V"])
    assert np.array_equal(merged["c"][outputs], W[prefix + "_c"])

for gate in range(3):
    assert np.count_nonzero(merged["W_hh"][gate*128:gate*128+64, 64:]) == 0
    assert np.count_nonzero(merged["W_hh"][gate*128+64:(gate+1)*128, :64]) == 0
assert np.count_nonzero(merged["V"][:4, 64:]) == 0
assert np.count_nonzero(merged["V"][4:, :64]) == 0

for name, array in merged.items():
    assert array.dtype == np.float64
    assert np.all(np.isfinite(array))
    assert np.max(np.abs(array)) <= 1e8

assert sum(array.size for array in merged.values()) == 54024
os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **merged)
print("Saved /work/answer.npz")
print("Verified exact source-block copies, zero cross-connections, and parameter limits.")
print({name: array.shape for name, array in merged.items()})
