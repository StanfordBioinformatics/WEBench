# WHY: Compare EXECUTE measurements for the fixed candidate and summarize observed events.
import numpy as np
a = np.load("/work/pass_1.npz")["source__outputs"][0]
b = np.load("/work/pass_2.npz")["answer__outputs"][0]
reference = a[::6]
difference = b[:len(reference)] - reference
print("Compared target steps 0 through", len(reference)-1)
print("Maximum absolute error:", np.max(np.abs(difference)))
base = np.load("/work/source_weights.npz")["c"]
for label, data in [("source, pass 1", a), ("target, pass 2", b)]:
    print(label)
    for j in range(4):
        where = np.flatnonzero(data[:, j] != base[j])
        print(" output", j, "event steps:", where.tolist(),
              "event values:", np.unique(data[where, j]).tolist())
assert np.all(difference == 0)
