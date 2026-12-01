# WHY: Measure prediction agreement and float32 logit differences from the saved sanity-check results.
import numpy as np
R = np.load("/work/pass_1.npz")
print("Saved keys:", R.files)
merged = R["answer__outputs"]
for name, start, stop in (("A",0,8), ("B",8,17)):
    reference = R[name+"__outputs"]
    candidate = merged[:,start:stop]
    print(name,
          "matching predictions", int(np.sum(np.argmax(reference,axis=1) == np.argmax(candidate,axis=1))),
          "of", len(reference),
          "maximum absolute logit difference", float(np.max(np.abs(reference-candidate))))
