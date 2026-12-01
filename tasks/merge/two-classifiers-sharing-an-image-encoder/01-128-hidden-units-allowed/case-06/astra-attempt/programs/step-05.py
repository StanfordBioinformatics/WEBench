# WHY: Summarize the fixed candidate's EXECUTE results; no fitting or network evaluation is performed.
import numpy as np

R = np.load("/work/pass_1.npz")
print("Saved result keys:", R.files)
candidate = R["answer__outputs"]
for name, start, stop in (("A", 0, 8), ("B", 8, 17)):
    original = R[name+"__outputs"]
    merged = candidate[:, start:stop]
    print(name,
          "max absolute logit discrepancy:", float(np.max(np.abs(original-merged))),
          "prediction agreement:", int(np.sum(original.argmax(1) == merged.argmax(1))),
          "of", len(original))
