# WHY: Compare already-returned EXECUTE outputs; no network evaluation or fitting.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
merged = r["answer__outputs"]
for name, offset in (("A",0), ("B",8)):
    source = r[name+"__outputs"]
    candidate = merged[:,offset:offset+8]
    print(name,
          "max absolute logit difference:",
          float(np.max(np.abs(candidate-source))),
          "argmax agreements:",
          int(np.sum(np.argmax(candidate,axis=1)==np.argmax(source,axis=1))),
          "/", len(source))
