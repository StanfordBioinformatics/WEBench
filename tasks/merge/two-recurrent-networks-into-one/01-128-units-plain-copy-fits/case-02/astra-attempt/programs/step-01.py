# WHY: Construct an exact gate-wise direct sum of the two GRUs and verify weight routing.
import numpy as np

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

for prefix, offset, output_offset in (("A", 0, 0), ("B", 64, 4)):
    hidden = slice(offset, offset + 64)
    outputs = slice(output_offset, output_offset + 4)

    for gate in range(3):
        src = slice(gate * 64, (gate + 1) * 64)
        dst = slice(gate * 128 + offset, gate * 128 + offset + 64)

        merged["W_ih"][dst, :] = W[prefix + "_W_ih"][src, :]
        merged["W_hh"][dst, hidden] = W[prefix + "_W_hh"][src, :]
        merged["b_ih"][dst] = W[prefix + "_b_ih"][src]
        merged["b_hh"][dst] = W[prefix + "_b_hh"][src]

        assert np.array_equal(merged["W_ih"][dst], W[prefix + "_W_ih"][src])
        assert np.array_equal(merged["W_hh"][dst, hidden], W[prefix + "_W_hh"][src])
        for bias in ("b_ih", "b_hh"):
            assert np.array_equal(merged[bias][dst], W[prefix + "_" + bias][src])

        other_hidden = slice(64, 128) if offset == 0 else slice(0, 64)
        assert np.count_nonzero(merged["W_hh"][dst, other_hidden]) == 0

    merged["V"][outputs, hidden] = W[prefix + "_V"]
    merged["c"][outputs] = W[prefix + "_c"]
    assert np.array_equal(merged["V"][outputs, hidden], W[prefix + "_V"])
    assert np.array_equal(merged["c"][outputs], W[prefix + "_c"])
    assert np.count_nonzero(merged["V"][outputs, other_hidden]) == 0

for name, array in merged.items():
    assert array.shape == shapes[name]
    assert array.dtype == np.float64
    assert np.all(np.isfinite(array))
    assert np.max(np.abs(array)) <= 1e8

np.savez("/work/answer.npz", **merged)
print("Saved /work/answer.npz")
print("Verified source copies, zero cross-blocks, shapes, float64, finiteness and magnitude limits.")
print("Parameter count:", sum(array.size for array in merged.values()))
print("Maximum absolute entry:", max(float(np.max(np.abs(a))) for a in merged.values()))
