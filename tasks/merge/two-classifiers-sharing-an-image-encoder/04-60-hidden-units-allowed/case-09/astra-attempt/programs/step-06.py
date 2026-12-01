# WHY: Summarize the already-built candidate's EXECUTE results without fitting or modification.
import numpy as np
R = np.load("/work/pass_1.npz")
print("Saved result keys:", R.files)
merged = R["answer__outputs"]
for name, start in (("A", 0), ("B", 9)):
    source = R[name+"__outputs"]
    candidate = merged[:, start:start+9]
    print(name,
          "maximum absolute logit error", np.max(np.abs(candidate-source)),
          "prediction agreements", int(np.sum(np.argmax(candidate, axis=1) ==
                                               np.argmax(source, axis=1))),
          "of", len(source))
