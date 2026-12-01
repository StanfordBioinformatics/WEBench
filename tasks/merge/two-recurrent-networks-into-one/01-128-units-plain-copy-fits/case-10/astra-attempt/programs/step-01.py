# WHY: Merge the source weights algebraically, without running either network.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
shapes = {
    "W_ih": (384, 8),
    "W_hh": (384, 128),
    "b_ih": (384,),
    "b_hh": (384,),
    "V": (8, 128),
    "c": (8,),
}
P = {name: np.zeros(shape, dtype=np.float64)
     for name, shape in shapes.items()}

for prefix, offset, output_offset in [("A", 0, 0), ("B", 64, 4)]:
    cols = slice(offset, offset + 64)
    other_cols = slice(64, 128) if offset == 0 else slice(0, 64)
    for gate in range(3):  # reset, update, candidate
        src = slice(gate * 64, (gate + 1) * 64)
        dst = slice(gate * 128 + offset, gate * 128 + offset + 64)
        P["W_ih"][dst] = W[f"{prefix}_W_ih"][src]
        P["W_hh"][dst, cols] = W[f"{prefix}_W_hh"][src]
        for name in ("b_ih", "b_hh"):
            P[name][dst] = W[f"{prefix}_{name}"][src]

        assert np.array_equal(P["W_ih"][dst], W[f"{prefix}_W_ih"][src])
        assert np.array_equal(P["W_hh"][dst, cols], W[f"{prefix}_W_hh"][src])
        assert np.count_nonzero(P["W_hh"][dst, other_cols]) == 0
        for name in ("b_ih", "b_hh"):
            assert np.array_equal(P[name][dst], W[f"{prefix}_{name}"][src])

    outs = slice(output_offset, output_offset + 4)
    P["V"][outs, cols] = W[f"{prefix}_V"]
    P["c"][outs] = W[f"{prefix}_c"]
    assert np.array_equal(P["V"][outs, cols], W[f"{prefix}_V"])
    assert np.count_nonzero(P["V"][outs, other_cols]) == 0
    assert np.array_equal(P["c"][outs], W[f"{prefix}_c"])

for name, value in P.items():
    assert value.shape == shapes[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e8

assert sum(value.size for value in P.values()) == 54024
np.savez("/work/answer.npz", **P)

with np.load("/work/answer.npz", allow_pickle=False) as saved:
    assert set(saved.files) == set(P)
    for name in P:
        assert np.array_equal(saved[name], P[name])
        assert saved[name].dtype == np.float64

print("Saved /work/answer.npz: 54,024 float64 parameters.")
print("Verified shapes, finite/range limits, exact source copies, zero cross-blocks, and file round-trip.")
