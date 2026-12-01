# WHY: Compare outputs already measured by EXECUTE, without running a network.
import numpy as np
s = np.load("/work/pass_1.npz")["source__outputs"][0]
t = np.load("/work/pass_2.npz")["answer__outputs"][0]
reference = s[::4]
error = np.abs(t[:len(reference)] - reference)
print("Compared target steps 0 through", len(reference)-1)
print("Maximum absolute error:", error.max())
print("Exact equality:", np.array_equal(t[:len(reference)], reference))
baseline = W["c"]
for label, outputs in [("source, pass 1", s), ("target, pass 2", t)]:
    print(label)
    for j in range(4):
        positions = np.flatnonzero(outputs[:, j] != baseline[j])
        print(" output", j, "pulse steps:", positions.tolist(),
              "pulse values:", np.unique(outputs[positions, j]).tolist())
