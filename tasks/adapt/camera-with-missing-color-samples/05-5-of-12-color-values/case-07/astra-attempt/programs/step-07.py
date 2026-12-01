# WHY: Summarise the fixed equivalence tests and validate the saved file;
# no weights are selected or changed using these results.
import numpy as np
a = np.load("/work/pass_1.npz")
b = np.load("/work/pass_2.npz")
u = a["source__outputs"]
v = b["answer__outputs"]
print("Maximum absolute logit difference:",np.max(np.abs(u-v)))
print("RMS logit difference:",np.sqrt(np.mean((u-v)**2)))
print("Probe argmax agreement:",np.sum(u.argmax(1)==v.argmax(1)),"of",len(u))
S = np.load("/work/source_weights.npz")
T = np.load("/work/answer.npz")
expected = set(S.files)-{"cam_resp"}
assert set(T.files)==expected
for k in expected:
    assert T[k].shape==S[k].shape
    assert T[k].dtype==np.float64
    assert np.all(np.isfinite(T[k]))
    assert np.max(np.abs(T[k]))<=1e6
    if k.endswith("_var"):
        assert np.all(T[k]>=0)
print("All 35 arrays satisfy the requested local schema checks.")
