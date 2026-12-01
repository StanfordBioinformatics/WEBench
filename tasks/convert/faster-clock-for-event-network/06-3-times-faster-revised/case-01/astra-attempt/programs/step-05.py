# WHY: Compare only outputs returned by EXECUTE; do not evaluate either network.
import numpy as np

with np.load("/work/pass_1.npz") as f:
    source = f["source__outputs"][0]
with np.load("/work/pass_2.npz") as f:
    target = f["answer__outputs"][0]

reference = source[::3]
error = np.abs(target[:len(reference)] - reference)
print("Compared target steps: 0 through", len(reference)-1)
print("Maximum absolute error:", error.max())
assert np.all(error <= 1e-6)

baseline = np.asarray(W["c"])
for name, outputs in [("source, pass 1", source), ("target, pass 2", target)]:
    print(name)
    for j in range(4):
        events = np.flatnonzero(outputs[:, j] != baseline[j])
        print(" output", j, "observed event steps:", events.tolist(),
              "observed values:", np.unique(outputs[events, j]).tolist())
