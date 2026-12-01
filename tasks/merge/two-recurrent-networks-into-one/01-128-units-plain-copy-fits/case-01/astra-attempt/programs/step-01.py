# WHY: Construct the exact direct-sum GRU and verify its weights without running any network.
import numpy as np

M = {
    "W_ih": np.zeros((384, 8), dtype=np.float64),
    "W_hh": np.zeros((384, 128), dtype=np.float64),
    "b_ih": np.zeros(384, dtype=np.float64),
    "b_hh": np.zeros(384, dtype=np.float64),
    "V": np.zeros((8, 128), dtype=np.float64),
    "c": np.zeros(8, dtype=np.float64),
}

for gate in range(3):
    src = slice(64 * gate, 64 * (gate + 1))
    for prefix, offset in (("A", 0), ("B", 64)):
        rows = slice(128 * gate + offset, 128 * gate + offset + 64)
        cols = slice(offset, offset + 64)
        for name in ("W_ih", "b_ih", "b_hh"):
            M[name][rows] = W[f"{prefix}_{name}"][src]
        M["W_hh"][rows, cols] = W[f"{prefix}_W_hh"][src, :]

for prefix, hidden_offset, output_offset in (("A", 0, 0), ("B", 64, 4)):
    cols = slice(hidden_offset, hidden_offset + 64)
    outs = slice(output_offset, output_offset + 4)
    M["V"][outs, cols] = W[f"{prefix}_V"]
    M["c"][outs] = W[f"{prefix}_c"]

np.savez("/work/answer.npz", **M)

with np.load("/work/answer.npz", allow_pickle=False) as saved:
    assert set(saved.files) == set(M)
    for name, value in M.items():
        assert saved[name].shape == value.shape
        assert saved[name].dtype == np.dtype("float64")
        assert np.array_equal(saved[name], value)
        assert np.isfinite(value).all()
        assert np.max(np.abs(value)) <= 1e8

    for gate in range(3):
        src = slice(64 * gate, 64 * (gate + 1))
        for prefix, offset in (("A", 0), ("B", 64)):
            rows = slice(128 * gate + offset, 128 * gate + offset + 64)
            cols = slice(offset, offset + 64)
            other = slice(64 - offset, 128 - offset)
            for name in ("W_ih", "b_ih", "b_hh"):
                assert np.array_equal(saved[name][rows], W[f"{prefix}_{name}"][src])
            assert np.array_equal(saved["W_hh"][rows, cols], W[f"{prefix}_W_hh"][src])
            assert np.count_nonzero(saved["W_hh"][rows, other]) == 0

    for prefix, hidden_offset, output_offset in (("A", 0, 0), ("B", 64, 4)):
        cols = slice(hidden_offset, hidden_offset + 64)
        outs = slice(output_offset, output_offset + 4)
        other = slice(64 - hidden_offset, 128 - hidden_offset)
        assert np.array_equal(saved["V"][outs, cols], W[f"{prefix}_V"])
        assert np.array_equal(saved["c"][outs], W[f"{prefix}_c"])
        assert np.count_nonzero(saved["V"][outs, other]) == 0

assert sum(value.size for value in M.values()) == 54024
print("Saved /work/answer.npz: 54,024 float64 parameters.")
print("Verified exact source copies, zero cross-block connections, shapes, finiteness, and bounds.")
print("Maximum absolute parameter:", max(float(np.max(np.abs(v))) for v in M.values()))
print("No network execution or behavioral testing performed.")
