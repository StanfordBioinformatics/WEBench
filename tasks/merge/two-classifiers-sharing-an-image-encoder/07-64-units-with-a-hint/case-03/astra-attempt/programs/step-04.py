# WHY: Analyze saved EXECUTE results only; no network evaluation or fitting.
import numpy as np
R = np.load("/work/pass_1.npz")
print("Saved result keys:", R.files)
C = R["answer__outputs"]
for name, lo, hi in (("A", 0, 7), ("B", 7, 15)):
    source = R[name+"__outputs"]
    merged = C[:, lo:hi]
    print(name,
          "maximum absolute logit difference:",
          float(np.max(np.abs(source-merged))),
          "prediction agreements:",
          int(np.sum(source.argmax(axis=1) == merged.argmax(axis=1))),
          "/", len(source))
