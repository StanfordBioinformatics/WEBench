# WHY: Measure discrepancies in saved EXECUTE results only; no network
# evaluation, fitting, or weight changes are performed.
import numpy as np

max_absolute = 0.0
max_scaled = 0.0
count = 0
for i in (1,2,3):
    with np.load(f"/work/pass_{i}.npz") as p:
        print(f"Pass {i} stored keys:", p.files)
        source_keys = [k for k in p.files if "source" in k and "outputs" in k]
        answer_keys = [k for k in p.files if "answer" in k and "outputs" in k]
        assert len(source_keys) == len(answer_keys) == 1
        source = p[source_keys[0]]
        answer = p[answer_keys[0]]
        error = np.abs(answer-source)
        scaled = error / np.maximum(1.,np.abs(source))
        print(f"Pass {i}: max absolute error {error.max():.17g}, "
              f"max scaled error {scaled.max():.17g}")
        max_absolute = max(max_absolute,float(error.max()))
        max_scaled = max(max_scaled,float(scaled.max()))
        count += source.shape[0]
print("Total tested inputs:",count)
print("Overall maximum absolute error:",max_absolute)
print("Overall maximum scaled error:",max_scaled)
