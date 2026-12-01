# WHY: Summarize already-returned EXECUTE results; no network evaluation or fitting.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
merged = r["answer__outputs"]
for name, lo, hi in [("A",0,7), ("B",7,15)]:
    original = r[name+"__outputs"]
    candidate = merged[:,lo:hi]
    print(name,
          "max absolute logit difference:", float(np.max(np.abs(original-candidate))),
          "matching predictions:", int(np.sum(original.argmax(1)==candidate.argmax(1))),
          "of", len(original))
