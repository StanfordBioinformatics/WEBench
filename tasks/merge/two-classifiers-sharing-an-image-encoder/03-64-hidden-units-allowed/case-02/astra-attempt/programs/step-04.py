# WHY: Summarize the fixed candidate's EXECUTE results; this does not run a network or fit/change weights.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved keys:", r.files)
merged = r["answer__outputs"]
for name, start in (("A", 0), ("B", 8)):
    original = r[name+"__outputs"]
    candidate = merged[:, start:start+8]
    print(name,
          "max absolute logit difference:", float(np.max(np.abs(original-candidate))),
          "matching predictions:", int(np.sum(np.argmax(original,axis=1) == np.argmax(candidate,axis=1))),
          "of", len(original))
