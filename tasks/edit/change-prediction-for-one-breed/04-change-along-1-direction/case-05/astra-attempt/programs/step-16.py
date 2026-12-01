# WHY: Replace the potentially ambiguous data-derived inverse metric with a weights-only metric.
import numpy as np, json
head = np.load("/work/head.npz")
A = head["A"]
ridge = np.sum(A*A) / A.shape[1]
metric = A.T @ A + ridge*np.eye(A.shape[1])
# This matrix depends only on network weights, not examples or EXECUTE results.
M = np.linalg.solve(metric, np.eye(A.shape[1]))
np.save("/work/weight_metric.npy", M)
with open("/work/design.json") as f:
    design = json.load(f)
design["ridge"] = "sum(fc1_w**2)/128"
design["direction"] = "M @ (target_mean - all_mean), normalized by its inner product with target_mean - all_mean"
design["metric"] = "M = inverse(fc1_w.T @ fc1_w + ridge*I); weights only"
design["empirical_covariance_used_for_edit"] = False
with open("/work/design.json","w") as f:
    json.dump(design,f,indent=2)
print("Weights-only ridge:", ridge)
print("Metric eigenvalue range:", np.linalg.eigvalsh(M)[[0,-1]])
print("No candidate has been evaluated or used to choose this change.")
