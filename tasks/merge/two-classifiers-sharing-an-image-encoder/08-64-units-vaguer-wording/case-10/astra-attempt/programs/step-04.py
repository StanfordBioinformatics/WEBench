# WHY: Measure differences in saved EXECUTE outputs only; no network evaluation or fitting.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
candidate = r["answer__outputs"]
for X, lo, hi in [("A", 0, 8), ("B", 8, 14)]:
    source = r[X+"__outputs"]
    merged = candidate[:,lo:hi]
    print(X,
          "max absolute logit difference:", np.max(np.abs(source-merged)),
          "matching predictions:", int(np.sum(source.argmax(1)==merged.argmax(1))),
          "of", len(source))
