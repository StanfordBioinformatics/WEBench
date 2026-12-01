# WHY: Compare saved measurements and certify arithmetic bounds from weights only; no network is run.
import numpy as np

with np.load("/work/design_data.npz") as f:
    targets = f["edit_targets"]
with np.load("/work/pass_2.npz") as f:
    edit_error = np.max(np.abs(f["answer__outputs"] - targets))
with np.load("/work/pass_3.npz") as f:
    unchanged_error = np.max(np.abs(f["answer__outputs"] - f["source__outputs"]))

print("Pass 2 maximum edit error:", float(edit_error))
print("Pass 3 maximum non-edit difference:", float(unchanged_error))
assert edit_error == 0.0
assert unchanged_error == 0.0

with np.load("/work/answer.npz") as f:
    a = {k: f[k] for k in f.files}

assert all(np.array_equal(16*v, np.rint(16*v)) for v in a.values())
A = np.rint(16*a["W1"]).astype(np.int64)
c = np.rint(16*a["b1"]).astype(np.int64)
v = np.rint(16*a["Wo"]).astype(np.int64).ravel()
bias_numerator = int(np.rint(256*a["bo"][0]))

# Absolute-sum bounds over the entire Boolean domain, not point evaluations.
pre_numerator_bound = np.abs(A).sum(axis=0) + np.abs(c)
output_numerator_bound = (
    sum(int(p)*abs(int(w)) for p, w in zip(pre_numerator_bound, v))
    + abs(bias_numerator)
)
assert int(pre_numerator_bound.max()) < 2**53
assert output_numerator_bound < 2**53
print("Maximum preactivation numerator bound (scale 1/16):",
      int(pre_numerator_bound.max()))
print("Output absolute-sum numerator bound (scale 1/256):",
      output_numerator_bound)
print("Integer-grid bounds certify exact float64 arithmetic on Boolean inputs.")
