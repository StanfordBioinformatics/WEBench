# WHY: Measure discrepancies only from saved EXECUTE outputs; no network runs or fitting.
import numpy as np
max_abs = 0.0
max_normalized = 0.0
count = 0
for i in range(1,8):
    data = np.load(f"/work/pass_{i}.npz")
    if i == 1:
        print("Saved result keys:", data.files)
    source_key = next(k for k in data.files if "source" in k and "outputs" in k)
    answer_key = next(k for k in data.files if "answer" in k and "outputs" in k)
    source = data[source_key]
    target = data[answer_key]
    error = np.abs(target-source)
    normalized = error / np.maximum(1, np.abs(source))
    max_abs = max(max_abs, float(error.max()))
    max_normalized = max(max_normalized, float(normalized.max()))
    count += source.shape[0]
    assert np.all(normalized <= 1e-5)
print("Validation inputs:", count)
print("Maximum absolute error:", max_abs)
print("Maximum normalized error:", max_normalized)
print("Candidate unchanged since analytic construction.")
