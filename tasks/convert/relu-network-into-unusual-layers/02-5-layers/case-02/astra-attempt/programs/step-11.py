# WHY: Measure discrepancies in saved EXECUTE results; no network evaluation or weight changes.
import numpy as np
max_abs = 0.0
max_rel = 0.0
points = 0
for i in range(1, 7):
    with np.load(f"/work/pass_{i}.npz") as results:
        source = results["source__outputs"]
        target = results["answer__outputs"]
        error = np.abs(target-source)
        max_abs = max(max_abs, float(np.max(error)))
        max_rel = max(max_rel, float(np.max(error / np.maximum(1, np.abs(source)))))
        points += len(source)
print("EXECUTE passes: 1-6")
print("Inputs compared:", points)
print("Maximum absolute discrepancy:", max_abs)
print("Maximum tolerance-normalized relative discrepancy:", max_rel)
assert max_rel <= 1e-5
