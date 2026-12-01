# WHY: Construct the exact direct sum of the two GRUs and verify its weights.
import numpy as np
from pathlib import Path

Path("/work").mkdir(parents=True, exist_ok=True)
shapes = {
    "W_ih": (384, 8),
    "W_hh": (384, 128),
    "b_ih": (384,),
    "b_hh": (384,),
    "V": (8, 128),
    "c": (8,),
}
merged = {name: np.zeros(shape, dtype=np.float64)
          for name, shape in shapes.items()}

for s, prefix in enumerate(("A", "B")):
    cols = slice(64*s, 64*(s+1))
    other_cols = slice(64*(1-s), 64*(2-s))
    out_rows = slice(4*s, 4*(s+1))
    for gate in range(3):
        src_rows = slice(64*gate, 64*(gate+1))
        dst_rows = slice(128*gate + 64*s, 128*gate + 64*(s+1))
        for name in ("W_ih", "b_ih", "b_hh"):
            merged[name][dst_rows] = W[f"{prefix}_{name}"][src_rows]
            assert np.array_equal(
                merged[name][dst_rows], W[f"{prefix}_{name}"][src_rows])
        merged["W_hh"][dst_rows, cols] = W[f"{prefix}_W_hh"][src_rows]
        assert np.array_equal(
            merged["W_hh"][dst_rows, cols], W[f"{prefix}_W_hh"][src_rows])
        assert np.count_nonzero(merged["W_hh"][dst_rows, other_cols]) == 0
    merged["V"][out_rows, cols] = W[f"{prefix}_V"]
    merged["c"][out_rows] = W[f"{prefix}_c"]
    assert np.array_equal(merged["V"][out_rows, cols], W[f"{prefix}_V"])
    assert np.array_equal(merged["c"][out_rows], W[f"{prefix}_c"])
    assert np.count_nonzero(merged["V"][out_rows, other_cols]) == 0

for name, value in merged.items():
    assert value.shape == shapes[name]
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e8
assert sum(value.size for value in merged.values()) == 54024

np.savez("/work/answer.npz", **merged)
with np.load("/work/answer.npz") as saved:
    assert set(saved.files) == set(shapes)
    for name in shapes:
        assert np.array_equal(saved[name], merged[name])

print("Saved /work/answer.npz: 54,024 float64 parameters.")
print("Exact source-block copies, zero cross-block weights, bounds, and serialization verified.")
