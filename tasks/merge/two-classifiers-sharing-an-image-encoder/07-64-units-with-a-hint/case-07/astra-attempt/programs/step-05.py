# WHY: Measure numerical differences in EXECUTE results, without running a network or fitting weights.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Result keys:", r.files)
candidate = r["answer__outputs"]
for name, start, stop in [("A",0,6), ("B",6,13)]:
    reference = r[name+"__outputs"]
    merged = candidate[:,start:stop]
    print(name,
          "maximum absolute logit difference:", float(np.max(np.abs(merged-reference))),
          "prediction agreements:", int(np.sum(merged.argmax(1) == reference.argmax(1))),
          "of", len(reference))
