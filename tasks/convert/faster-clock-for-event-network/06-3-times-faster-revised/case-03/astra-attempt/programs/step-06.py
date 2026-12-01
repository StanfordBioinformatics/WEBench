# WHY: Compare measurements from EXECUTE passes 1–2, without fitting or executing.
import numpy as np

S = np.load("/work/pass_1.npz")["source__outputs"][0]
T = np.load("/work/pass_2.npz")["answer__outputs"][0]
sampled = S[::3]
delta = T[:len(sampled)] - sampled
print("Reclocked steps compared:", len(sampled))
print("Maximum absolute error:", np.max(np.abs(delta)))
print("Exact equality:", np.array_equal(T[:len(sampled)], sampled))

baseline = np.load("/work/answer.npz")["c"]
for label, measured in [("Source, pass 1", S), ("Target, pass 2", T)]:
    print(label)
    for j in range(4):
        times = np.flatnonzero(measured[:, j] != baseline[j])
        print(" output", j, "measured pulse steps:", times.tolist())

candidate = np.load("/work/answer.npz")
print("Largest submitted magnitude:",
      max(float(np.max(np.abs(candidate[k]))) for k in candidate.files))
print("Dtypes:", {k: str(candidate[k].dtype) for k in candidate.files})
