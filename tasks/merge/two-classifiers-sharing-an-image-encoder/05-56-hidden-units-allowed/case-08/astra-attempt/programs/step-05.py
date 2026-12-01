# WHY: Analyze EXECUTE pass 1 only; no network evaluation or fitting.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
candidate = r["answer__outputs"]
for name, start, stop in [("A", 0, 7), ("B", 7, 15)]:
    source = r[name+"__outputs"]
    merged = candidate[:, start:stop]
    print(name,
          "maximum absolute logit difference:", np.max(np.abs(merged-source)),
          "matching predictions:", np.sum(source.argmax(axis=1) == merged.argmax(axis=1)),
          "of", len(source))
