# WHY: Summarize EXECUTE validation results; no weights are fitted or changed.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
merged = r["answer__outputs"]
for name, sl in (("A", slice(0, 8)), ("B", slice(8, 14))):
    source = r[name+"__outputs"]
    candidate = merged[:, sl]
    print(name,
          "max absolute logit error:", float(np.max(np.abs(candidate-source))),
          "matching predictions:", int(np.sum(np.argmax(candidate, axis=1)
                                              == np.argmax(source, axis=1))),
          "of", len(source))
