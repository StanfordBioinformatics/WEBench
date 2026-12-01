# WHY: Compare already-returned EXECUTE outputs; no network evaluation or fitting.
import numpy as np
P = np.load("/work/pass_1.npz")
print("Saved result keys:", P.files)
for head, offset in (("A",0), ("B",7)):
    source = P[head+"__outputs"].astype(np.float64)
    merged = P["answer__outputs"][:,offset:offset+7].astype(np.float64)
    target = source - source[:,6:7]
    print(head,
          "max absolute contrast discrepancy:", np.max(np.abs(merged-target)),
          "matching predictions:", np.sum(source.argmax(axis=1)==merged.argmax(axis=1)),
          "/", len(source))
