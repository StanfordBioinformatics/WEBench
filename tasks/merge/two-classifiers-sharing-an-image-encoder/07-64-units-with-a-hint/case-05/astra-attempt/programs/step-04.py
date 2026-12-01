# WHY: Analyze outputs from EXECUTE pass 1; no network is run or fitted.
import numpy as np
R = np.load("/work/pass_1.npz")
merged = R["answer__outputs"]
for name, rows in (("A", slice(0, 8)), ("B", slice(8, 17))):
    original = R[name+"__outputs"]
    candidate = merged[:, rows]
    print(name, "maximum absolute logit error:",
          float(np.max(np.abs(candidate-original))))
    print(name, "matching probe predictions:",
          int(np.sum(np.argmax(candidate, axis=1) == np.argmax(original, axis=1))),
          "/", len(original))
