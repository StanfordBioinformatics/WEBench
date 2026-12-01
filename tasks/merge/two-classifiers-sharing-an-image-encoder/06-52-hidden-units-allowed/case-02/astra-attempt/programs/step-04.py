# WHY: Compare saved EXECUTE outputs for the already-built candidate; no network execution or fitting.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
merged = r["answer__outputs"]
for t, name in enumerate(("A", "B")):
    source = r[name+"__outputs"]
    candidate = merged[:,8*t:8*(t+1)]
    print(name,
          "prediction agreements:", int(np.sum(source.argmax(axis=1) == candidate.argmax(axis=1))),
          "/", len(source),
          "maximum absolute logit difference:", float(np.max(np.abs(source-candidate))))
