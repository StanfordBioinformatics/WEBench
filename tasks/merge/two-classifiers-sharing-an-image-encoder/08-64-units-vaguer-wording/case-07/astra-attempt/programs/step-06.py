# WHY: Compare outputs already returned by EXECUTE; no network evaluation or fitting.
import numpy as np
r=np.load("/work/pass_1.npz")
print("saved keys:",r.files)
candidate=r["answer__outputs"]
for name,sl in [("A",slice(0,6)),("B",slice(6,13))]:
    source=r[name+"__outputs"]
    merged=candidate[:,sl]
    print(name,
          "maximum absolute logit difference:",np.max(np.abs(merged-source)),
          "matching predictions:",int(np.sum(merged.argmax(axis=1)==source.argmax(axis=1))),
          "of",len(source))
