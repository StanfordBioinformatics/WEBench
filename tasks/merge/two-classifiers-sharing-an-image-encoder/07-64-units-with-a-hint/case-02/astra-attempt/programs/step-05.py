# WHY: Summarize the completed EXECUTE sanity check; no networks are run or weights fitted.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
candidate = r["answer__outputs"]
for name, offset in (("A", 0), ("B", 8)):
    source = r[name+"__outputs"]
    merged = candidate[:, offset:offset+8]
    print(name,
          "maximum absolute logit difference:", float(np.max(np.abs(source - merged))),
          "matching predictions:", int(np.sum(source.argmax(axis=1) == merged.argmax(axis=1))),
          "of", len(source))
