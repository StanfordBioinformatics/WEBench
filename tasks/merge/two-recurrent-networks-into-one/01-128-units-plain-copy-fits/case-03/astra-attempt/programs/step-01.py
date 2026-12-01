# WHY: build_direct_sum constructs the exact gate-wise merge and verifies weights only.
import numpy as np
from pathlib import Path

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

for j, prefix in enumerate(("A", "B")):
    hidden = slice(64*j, 64*(j+1))
    outputs = slice(4*j, 4*(j+1))
    for gate in range(3):
        src = slice(64*gate, 64*(gate+1))
        dst = slice(128*gate + 64*j, 128*gate + 64*(j+1))
        merged["W_ih"][dst] = W[f"{prefix}_W_ih"][src]
        merged["W_hh"][dst, hidden] = W[f"{prefix}_W_hh"][src]
        for name in ("b_ih", "b_hh"):
            merged[name][dst] = W[f"{prefix}_{name}"][src]
    merged["V"][outputs, hidden] = W[f"{prefix}_V"]
    merged["c"][outputs] = W[f"{prefix}_c"]

# Independently verify copied blocks and absence of cross-network coupling.
for j, prefix in enumerate(("A", "B")):
    hidden = slice(64*j, 64*(j+1))
    other = slice(64*(1-j), 64*(2-j))
    outputs = slice(4*j, 4*(j+1))
    for gate in range(3):
        src = slice(64*gate, 64*(gate+1))
        dst = slice(128*gate + 64*j, 128*gate + 64*(j+1))
        for name in ("W_ih", "b_ih", "b_hh"):
            assert np.array_equal(merged[name][dst], W[f"{prefix}_{name}"][src])
        assert np.array_equal(
            merged["W_hh"][dst, hidden], W[f"{prefix}_W_hh"][src])
        assert np.count_nonzero(merged["W_hh"][dst, other]) == 0
    assert np.array_equal(merged["V"][outputs, hidden], W[f"{prefix}_V"])
    assert np.count_nonzero(merged["V"][outputs, other]) == 0
    assert np.array_equal(merged["c"][outputs], W[f"{prefix}_c"])

for name, array in merged.items():
    assert array.shape == shapes[name]
    assert array.dtype == np.dtype("float64")
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e8

assert sum(array.size for array in merged.values()) == 54024
Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **merged)
print("Saved /work/answer.npz")
print("Verified all source blocks, zero cross-couplings, shapes, dtypes, and bounds.")
print("Parameters:", sum(array.size for array in merged.values()))
print("Maximum absolute entry:", max(np.max(np.abs(a)) for a in merged.values()))
