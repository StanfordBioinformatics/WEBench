# WHY: Analyze saved EXECUTE outputs and inspect the submitted tensors;
# neither network is evaluated here.
import numpy as np
source = np.load("/work/pass_3.npz")["source__outputs"]
target = np.load("/work/pass_4.npz")["answer__outputs"]
for i in range(len(source)):
    expected = source[i,::2]
    actual = target[i,:513]
    print("Validation case", i+1,
          "maximum error:", float(np.max(np.abs(actual-expected))),
          "exact equality:", np.array_equal(actual, expected))
    print("Observed nonconstant outputs:",
          np.flatnonzero(np.any(expected != W["c"], axis=0)).tolist())
    print("Observed event rows:",
          np.flatnonzero(np.any(expected != W["c"], axis=1)).tolist())

answer = np.load("/work/answer.npz")
shapes = {"W":(6,6), "b":(6,), "V":(4,6), "c":(4,), "h0":(6,)}
assert set(answer.files) == set(shapes)
for k, shape in shapes.items():
    assert answer[k].shape == shape
    assert answer[k].dtype == np.float64
    assert np.all(np.isfinite(answer[k]))
    assert np.max(np.abs(answer[k])) <= 1e12
    assert np.array_equal(answer[k], np.round(answer[k]))
print("Submission contains exactly the five required float64 integer tensors.")
