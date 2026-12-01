# WHY: Compare saved EXECUTE measurements; do not execute a network or fit weights.
import numpy as np

with np.load("/work/pass_1.npz") as f:
    source = f["source__outputs"][0]
with np.load("/work/pass_2.npz") as f:
    target = f["answer__outputs"][0]

count = min(len(target), (len(source) - 1) // 6 + 1)
difference = target[:count] - source[6 * np.arange(count)]
print("Compared target steps: 0 through", count - 1)
print("Maximum absolute error:", float(np.max(np.abs(difference))))
print("Exactly equal:", bool(np.array_equal(target[:count],
                                             source[6 * np.arange(count)])))

baseline = np.load("/work/answer.npz")["c"]
for label, recorded in [("source pass 1", source), ("target pass 2", target)]:
    print(label)
    for j in range(4):
        times = np.flatnonzero(recorded[:, j] != baseline[j])
        print(" output", j, "observed non-baseline steps:", times.tolist(),
              "observed values:", np.unique(recorded[times, j]).tolist())
