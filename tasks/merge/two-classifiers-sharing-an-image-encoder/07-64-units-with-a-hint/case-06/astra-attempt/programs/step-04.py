# WHY: Summarize saved EXECUTE outputs only; no network evaluation or fitting.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
candidate = r["answer__outputs"]
for name, start, end in [("A", 0, 8), ("B", 8, 17)]:
    source = r[name+"__outputs"]
    merged = candidate[:, start:end]
    print(name,
          "matching predictions:", int(np.sum(source.argmax(axis=1) == merged.argmax(axis=1))),
          "/", len(source),
          "maximum absolute logit difference:", float(np.max(np.abs(source-merged))))
