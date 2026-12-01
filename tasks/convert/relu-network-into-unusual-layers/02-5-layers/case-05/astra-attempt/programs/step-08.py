# WHY: Measure errors from EXECUTE results only, without running any network.
import numpy as np

max_abs = 0.0
max_normalized = 0.0
count = 0
for i in (1, 2, 3):
    with np.load(f"/work/pass_{i}.npz") as data:
        print(f"Pass {i} saved keys:", data.files)
        source = data["source__outputs"]
        target = data["answer__outputs"]
        error = np.abs(target - source)
        normalized = error / np.maximum(1.0, np.abs(source))
        max_abs = max(max_abs, float(np.max(error)))
        max_normalized = max(max_normalized, float(np.max(normalized)))
        count += source.shape[0]
        print("  maximum absolute error:", np.max(error))
        print("  maximum normalized error:", np.max(normalized))
        assert np.all(normalized <= 1e-5)
print("Total tested points:", count)
print("Overall maximum absolute error:", max_abs)
print("Overall maximum normalized error:", max_normalized)
