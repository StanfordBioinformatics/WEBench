# WHY: Summarize already-returned EXECUTE outputs; no network execution or weight fitting.
import numpy as np
R = np.load("/work/pass_1.npz")
print("Saved result keys:", R.files)
merged = R["answer__outputs"]
for name, start in [("A", 0), ("B", 9)]:
    original = R[name+"__outputs"]
    candidate = merged[:, start:start+9]
    print(name,
          "maximum absolute logit difference:", float(np.max(np.abs(original-candidate))),
          "prediction agreements:", int(np.sum(original.argmax(axis=1) == candidate.argmax(axis=1))),
          "of", len(original))
