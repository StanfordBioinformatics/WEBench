# WHY: Measure numerical differences in existing EXECUTE results without evaluating or fitting any network.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
merged = r["answer__outputs"]
for name, lo, hi in (("A",0,6), ("B",6,13)):
    original = r[name+"__outputs"]
    candidate = merged[:,lo:hi]
    print(name, "maximum absolute logit difference:",
          float(np.max(np.abs(original-candidate))))
    print(name, "matching predictions:",
          int(np.sum(original.argmax(axis=1) == candidate.argmax(axis=1))),
          "of", len(original))
