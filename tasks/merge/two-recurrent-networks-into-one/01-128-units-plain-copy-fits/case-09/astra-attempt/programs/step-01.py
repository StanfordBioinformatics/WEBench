# WHY: Build an exact direct-sum GRU by copying source weights into independent
# hidden-state blocks; validate weights only, without running any network.
import numpy as np
from pathlib import Path

H = 128
h = 64
merged = {
    "W_ih": np.zeros((3 * H, 8), dtype=np.float64),
    "W_hh": np.zeros((3 * H, H), dtype=np.float64),
    "b_ih": np.zeros(3 * H, dtype=np.float64),
    "b_hh": np.zeros(3 * H, dtype=np.float64),
    "V": np.zeros((8, H), dtype=np.float64),
    "c": np.zeros(8, dtype=np.float64),
}

for source, offset, output_offset in [("A", 0, 0), ("B", 64, 4)]:
    hidden = slice(offset, offset + h)
    outputs = slice(output_offset, output_offset + 4)
    for gate in range(3):
        src_rows = slice(gate * h, (gate + 1) * h)
        dst_rows = slice(gate * H + offset, gate * H + offset + h)
        for name in ("W_ih", "b_ih", "b_hh"):
            merged[name][dst_rows] = W[f"{source}_{name}"][src_rows]
            assert np.array_equal(
                merged[name][dst_rows], W[f"{source}_{name}"][src_rows]
            )
        merged["W_hh"][dst_rows, hidden] = W[f"{source}_W_hh"][src_rows]
        assert np.array_equal(
            merged["W_hh"][dst_rows, hidden],
            W[f"{source}_W_hh"][src_rows]
        )

    merged["V"][outputs, hidden] = W[f"{source}_V"]
    merged["c"][outputs] = W[f"{source}_c"]
    assert np.array_equal(merged["V"][outputs, hidden], W[f"{source}_V"])
    assert np.array_equal(merged["c"][outputs], W[f"{source}_c"])

for gate in range(3):
    base = gate * H
    assert np.count_nonzero(merged["W_hh"][base:base+h, h:]) == 0
    assert np.count_nonzero(merged["W_hh"][base+h:base+H, :h]) == 0
assert np.count_nonzero(merged["V"][:4, h:]) == 0
assert np.count_nonzero(merged["V"][4:, :h]) == 0

for name, array in merged.items():
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e8

assert sum(array.size for array in merged.values()) == 54024
Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **merged)

with np.load("/work/answer.npz", allow_pickle=False) as saved:
    assert set(saved.files) == set(merged)
    for name in merged:
        assert np.array_equal(saved[name], merged[name])

print("Build block: source copies, zero cross-blocks, dtype, bounds, and saved file verified.")
print({name: array.shape for name, array in merged.items()})
print("Maximum absolute weight:", max(np.max(np.abs(a)) for a in merged.values()))
print("Saved /work/answer.npz; no network execution performed.")
