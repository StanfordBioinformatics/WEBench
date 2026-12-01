# WHY: Summarize the completed equivalence test; this does not select or modify weights.
import numpy as np
P = np.load("/work/pass_1.npz")
print("Saved result arrays:",P.files)
a = P["answer__outputs"][0::2]
b = P["folding_reference__outputs"][1::2]
print("Maximum absolute paired-logit difference:",np.max(np.abs(a-b)))
print("Paired argmax agreement:",np.sum(a.argmax(axis=1)==b.argmax(axis=1)),"of",len(a))
print("All paired logits finite:",np.isfinite(a).all() and np.isfinite(b).all())
A = np.load("/work/answer.npz")
assert len(A.files) == 35
assert all(A[k].dtype == np.float64 and np.isfinite(A[k]).all()
           and np.max(np.abs(A[k])) <= 1e6 for k in A.files)
assert all(np.min(A[f"bn{i}_var"]) >= 0 for i in range(1,7))
print("Submission remains unchanged and satisfies array constraints.")
