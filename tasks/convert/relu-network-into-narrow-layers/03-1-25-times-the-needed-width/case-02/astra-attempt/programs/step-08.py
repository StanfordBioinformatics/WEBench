# WHY: Analyze outputs already obtained through EXECUTE; no networks are run or fitted.
import numpy as np
max_abs = 0.0
max_normalized = 0.0
total = 0
for i in range(1,5):
    with np.load(f"/work/pass_{i}.npz") as data:
        source = data["source__outputs"]
        target = data["answer__outputs"]
        error = np.abs(target-source)
        normalized = error/np.maximum(1.0,np.abs(source))
        total += len(source)
        max_abs = max(max_abs,float(error.max()))
        max_normalized = max(max_normalized,float(normalized.max()))
        print(f"Pass {i}: max absolute error={error.max():.17g}, "
              f"max normalized error={normalized.max():.17g}")
print("Total tested points:", total)
print("Overall maximum absolute error:", max_abs)
print("Overall maximum normalized error:", max_normalized)
