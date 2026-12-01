# WHY: Analyze outputs already returned by EXECUTE; no network is run and no weights are fitted.
import numpy as np

r = np.load("/work/pass_1.npz")
source = r["source__outputs"]
target = r["answer__outputs"]
delta = target - source
per_vector_error = np.sqrt(np.mean(delta**2, axis=1))
N = 2.821890796522425

print("Vectors tested:", source.shape[0])
print("Maximum absolute logit error:", float(np.max(np.abs(delta))))
print("Relative RMS error:", float(np.sqrt(np.mean(delta**2)) / N))
print("Maximum per-vector relative error:", float(np.max(per_vector_error) / N))
print("Matching top classes:", int(np.sum(np.argmax(source, axis=1) == np.argmax(target, axis=1))))
