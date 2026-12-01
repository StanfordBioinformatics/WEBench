# WHY: Analyze only saved EXECUTE outputs and inspect submission bounds;
# no recurrent network is evaluated here.
import numpy as np
s = np.load("/work/pass_3.npz")["source__outputs"]
t = np.load("/work/pass_4.npz")["answer__outputs"]
print("Passes 3-4 maximum absolute error:", np.max(np.abs(s-t)))
print("Per-output maximum error:", np.max(np.abs(s-t), axis=(0,1)))
print("Exactly equal:", np.array_equal(s,t))
for j in range(4):
    print("Observed source output", j, "values:", np.unique(s[...,j]))

with np.load("/work/answer.npz") as z:
    expected = {"W": (6,6), "b": (6,), "V": (4,6), "c": (4,), "h0": (6,)}
    assert set(z.files) == set(expected)
    for k, shape in expected.items():
        a = z[k]
        assert a.shape == shape and a.dtype == np.float64
        assert np.all(np.isfinite(a)) and np.max(np.abs(a)) <= 1e12
        assert np.all(a == np.floor(a))
    print("Submission: six units; finite integer float64 entries; bounds satisfied.")
