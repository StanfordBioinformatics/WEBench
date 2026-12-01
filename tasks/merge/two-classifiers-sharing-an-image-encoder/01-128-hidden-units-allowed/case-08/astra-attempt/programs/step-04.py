# WHY: Measure discrepancies in already-returned EXECUTE outputs; no network evaluation or fitting.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved keys:", r.files)
merged = r["answer__outputs"]
for name, start, stop in (("A", 0, 7), ("B", 7, 15)):
    source = r[name+"__outputs"]
    candidate = merged[:, start:stop]
    print(name,
          "matching predictions:", int(np.sum(source.argmax(axis=1) == candidate.argmax(axis=1))),
          "/", len(source),
          "maximum absolute logit difference:", float(np.max(np.abs(source-candidate))))
