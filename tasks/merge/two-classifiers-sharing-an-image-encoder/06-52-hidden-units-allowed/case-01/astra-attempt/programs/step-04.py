# WHY: Analyze outputs already returned by EXECUTE, without evaluating a network or fitting weights.
import numpy as np
R = np.load("/work/pass_1.npz")
print("Saved result keys:", R.files)
merged = R["answer__outputs"]
for name, cols in (("A", slice(0,9)), ("B", slice(9,15))):
    source = R[name+"__outputs"]
    candidate = merged[:, cols]
    agree = np.argmax(source, axis=1) == np.argmax(candidate, axis=1)
    print(name, "probe agreement:", int(agree.sum()), "/", len(agree))
    print(name, "maximum absolute logit difference:", float(np.max(np.abs(source-candidate))))
