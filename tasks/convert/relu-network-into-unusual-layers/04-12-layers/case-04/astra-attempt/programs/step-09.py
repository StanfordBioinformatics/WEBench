# WHY: Summarize saved EXECUTE measurements only; no network evaluation.
import numpy as np
max_abs = 0.
max_fraction = 0.
count = 0
for i in range(1,5):
    P = np.load(f"/work/pass_{i}.npz")
    source, target = P["source__outputs"], P["answer__outputs"]
    err = np.abs(target-source)
    max_abs = max(max_abs, float(err.max()))
    max_fraction = max(max_fraction,
                       float((err/(1e-5*np.maximum(1,np.abs(source)))).max()))
    count += len(source)
print("Tested points:", count)
print("Maximum absolute error:", max_abs)
print("Maximum fraction of allowed tolerance:", max_fraction)
T = np.load("/work/answer.npz")
print("Submission tensor count:", len(T.files))
print("All tensors float64:", all(T[k].dtype == np.float64 for k in T.files))
