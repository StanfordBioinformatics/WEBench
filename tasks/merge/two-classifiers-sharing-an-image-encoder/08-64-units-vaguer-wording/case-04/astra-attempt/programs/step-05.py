# WHY: Measure discrepancies using only EXECUTE-returned outputs, without evaluating any network or fitting weights.
import numpy as np
r=np.load("/work/pass_1.npz")
print("Returned arrays:",r.files)
merged=r["answer__outputs"]
for k,name in enumerate(["A","B"]):
    source=r[name+"__outputs"]
    candidate=merged[:,7*k:7*(k+1)]
    print(name,
          "max absolute logit difference:",float(np.max(np.abs(candidate-source))),
          "matching predictions:",int(np.sum(np.argmax(candidate,axis=1)==np.argmax(source,axis=1))),
          "of",len(source))
