# WHY: FINAL-VERIFICATION — compare existing EXECUTE outputs and verify static
# weight/phase identities. This does not run a network or modify weights.
import numpy as np

with np.load("/work/pass_1.npz") as a, np.load("/work/pass_3.npz") as b:
    ys = a["source__outputs"]
    yt = b["answer__outputs"]
    print("Passes 1 and 3 exactly equal:", np.array_equal(ys, yt))
    print("Maximum absolute error:", np.max(np.abs(ys - yt)))
    print("Steps compared:", ys.shape[1])
    assert np.array_equal(ys, yt)

periods = np.array([63, 2646, 441, 29106], dtype=np.int64)
residues = np.array([5, 1267, 384, 11852], dtype=np.int64)

# Exact congruence/counter identities from the normalized source weights.
assert (residues[0] - 1 + 3) % 7 == 0
assert (residues[0] + 4) % 9 == 0
assert periods[2] == 7 * periods[0]
assert residues[2] == residues[0] + (7 - 0 - 1)*periods[0] + 1
assert periods[1] == 6 * periods[2]
assert residues[1] == residues[2] + (6 - 3 - 1)*periods[2] + 1
assert periods[3] == np.lcm(periods[1], 11)
assert (residues[3] - 1 - residues[1]) % periods[1] == 0
assert (residues[3] + 6) % 11 == 0

with np.load("/work/answer.npz") as f:
    assert set(f.files) == {"W", "b", "V", "c", "h0"}
    assert np.array_equal(f["h0"][::2] + residues, periods - 1)
    assert np.all(f["h0"][1::2] == 0)
    for j, period in enumerate(periods):
        q, p = 2*j, 2*j + 1
        assert f["W"][q, q] == f["W"][p, q] == 1
        assert f["W"][q, p] == f["W"][p, p] == -period
        assert f["b"][q] == 1
        assert f["b"][p] == 3 - period
    assert all(f[k].dtype == np.float64 for k in f.files)
    assert all(np.max(np.abs(f[k])) <= 1e12 for k in f.files)

print("Static phase and clock identities verified.")
print("Clock states remain bounded integers; target arithmetic is exact in float64.")
