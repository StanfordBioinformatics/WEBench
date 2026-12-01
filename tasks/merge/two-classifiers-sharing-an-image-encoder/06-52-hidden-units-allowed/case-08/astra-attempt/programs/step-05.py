# WHY: Summarize existing EXECUTE outputs only; no network execution or fitting.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
merged = r["answer__outputs"]
for name, start, stop in [("A",0,7), ("B",7,15)]:
    original = r[name+"__outputs"]
    candidate = merged[:,start:stop]
    print(name,
          "max absolute logit difference:", float(np.max(np.abs(candidate-original))),
          "matching predictions:", int(np.sum(candidate.argmax(axis=1)==original.argmax(axis=1))),
          "of", len(original))
