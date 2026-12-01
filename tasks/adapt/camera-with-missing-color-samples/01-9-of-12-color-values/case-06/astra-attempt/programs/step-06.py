# WHY: Summarize EXECUTE's validation results and audit the saved submission.
# This does not run a network or change any weights.
import numpy as np
P = np.load("/work/pass_1.npz")
print("Pass result keys:",P.files)
source = P["source__outputs"][::2]
adapted = P["answer__outputs"][1::2]
print("Maximum absolute paired logit difference:",np.max(np.abs(source-adapted)))
print("Paired logit RMS difference:",np.sqrt(np.mean((source-adapted)**2)))
print("Paired predicted-class matches:",np.sum(source.argmax(1)==adapted.argmax(1)),"of 4")

S = np.load("/work/source_weights.npz")
C = np.load("/work/answer.npz")
expected = set(S.files)-{"cam_resp"}
assert set(C.files) == expected
changed = []
for k in sorted(expected):
    a = C[k]
    assert a.shape == S[k].shape
    assert a.dtype == np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6
    if k.endswith("_var"):
        assert np.min(a) >= 0
    if not np.array_equal(a,S[k]):
        changed.append(k)
print("Changed arrays:",changed)
print("All 35 arrays passed the local schema and numerical-limit audit.")
