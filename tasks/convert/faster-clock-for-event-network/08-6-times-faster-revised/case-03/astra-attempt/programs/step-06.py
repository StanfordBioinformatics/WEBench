# WHY: Analyze permitted EXECUTE measurements without running networks or changing weights.
import numpy as np

sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("Pass 1 keys:", sfile.files)
print("Pass 2 keys:", tfile.files)
source = sfile["source__outputs"][0]
target = tfile["answer__outputs"][0]
baseline = np.load("/work/answer.npz")["c"]

for label, outputs in [("source", source), ("target", target)]:
    print(label, "observed events:")
    for j in range(4):
        indices = np.flatnonzero(outputs[:, j] != baseline[j])
        print(" output", j, "steps", indices.tolist(),
              "values", outputs[indices, j].tolist())

overlap = min(len(target), (len(source) - 1) // 6 + 1)
error = np.max(np.abs(target[:overlap] - source[0:6 * overlap:6]))
print("Compared target steps 0 through", overlap - 1)
print("Maximum absolute error:", error)

candidate = np.load("/work/answer.npz")
print("Maximum parameter magnitude:",
      max(float(np.max(np.abs(candidate[k]))) for k in candidate.files))
print("All candidate entries integral:",
      all(np.array_equal(candidate[k], np.rint(candidate[k]))
          for k in candidate.files))
