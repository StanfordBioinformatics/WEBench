# WHY: Summarize only the two predeclared algebraic-equivalence checks.
# Do not select or modify any network based on these outputs.
import numpy as np
import hashlib

P1=np.load("/work/pass_1.npz")
P2=np.load("/work/pass_2.npz")
P3=np.load("/work/pass_3.npz")
print("Saved pass keys:",P1.files,P2.files,P3.files)
a=P1["source__outputs"]
b=P2["cell_lmmse__outputs"]
c=P3["answer__outputs"]
d=P3["relay_gauge_check__outputs"]
print("Folding maximum absolute logit difference:",np.max(np.abs(a-b)))
print("Relay-gauge maximum absolute logit difference:",np.max(np.abs(c-d)))
print("All verification outputs finite:",
      all(np.isfinite(x).all() for x in [a,b,c,d]))
A=np.load("/work/answer.npz")
B=np.load("/work/spatial_moments_network.npz")
assert A.files==B.files and all(np.array_equal(A[k],B[k]) for k in A.files)
print("Submission unchanged from pre-EXECUTE design:",True)
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
print("No natural-photo agreement measurement was made.")
