# WHY: Compare only outputs obtained through EXECUTE; do not run either network.
import numpy as np
source_pass = np.load("/work/pass_1.npz")
target_pass = np.load("/work/pass_2.npz")
source_outputs = source_pass["source__outputs"][0]
target_outputs = target_pass["answer__outputs"][0]
required = source_outputs[::4]
observed = target_outputs[:len(required)]
error = np.abs(required - observed)
print("Compared target steps:", 0, "through", len(required)-1)
print("Maximum absolute error:", error.max())
print("Maximum error by output:", error.max(axis=0))
assert np.array_equal(required, observed)

a = np.load("/work/answer.npz")
print("Largest submitted coefficient magnitude:",
      max(float(np.max(np.abs(a[k]))) for k in a.files))
print("All submitted entries are integer-valued:",
      all(np.array_equal(a[k], np.rint(a[k])) for k in a.files))
