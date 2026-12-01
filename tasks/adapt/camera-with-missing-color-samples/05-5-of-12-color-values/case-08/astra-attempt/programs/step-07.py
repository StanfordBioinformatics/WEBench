# WHY: Compare the two EXECUTE results to verify the analytic folding;
# this comparison does not select or modify weights.
import numpy as np
p1=np.load("/work/pass_1.npz")
p2=np.load("/work/pass_2.npz")
a=p1["source__outputs"]
b=p2["answer__outputs"]
print("Maximum absolute logit difference:",np.max(np.abs(a-b)))
print("Matching verification argmaxes:",np.count_nonzero(a.argmax(axis=1)==b.argmax(axis=1)),"of",len(a))
N=np.load("/work/answer.npz")
print("All float64:",all(N[k].dtype==np.float64 for k in N.files))
print("All finite:",all(np.isfinite(N[k]).all() for k in N.files))
print("All BN variances nonnegative:",all((N[f"bn{i}_var"]>=0).all() for i in range(1,7)))
