# WHY: Summarize outputs already returned by EXECUTE; no network evaluation or fitting.
import numpy as np
R = np.load("/work/pass_1.npz")
print("Saved result keys:", R.files)
merged = R["answer__outputs"]
for name, sl in (("A", slice(0,8)), ("B", slice(8,14))):
    original = R[name+"__outputs"]
    candidate = merged[:,sl]
    errors = np.abs(candidate-original)
    agreements = np.argmax(candidate,axis=1) == np.argmax(original,axis=1)
    print(name, "max absolute logit error:", float(errors.max()),
          "prediction agreements:", int(agreements.sum()), "/", len(agreements))
