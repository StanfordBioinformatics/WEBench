# WHY: Analyze the EXECUTE verification results; no network evaluation or fitting.
import numpy as np
R = np.load("/work/pass_1.npz")
print("Saved result keys:", R.files)
candidate = R["answer__outputs"]
for head, sl in (("A", slice(0,7)), ("B", slice(7,15))):
    reference = R[head+"__outputs"]
    actual = candidate[:,sl]
    print(head,
          "max absolute logit difference:", float(np.max(np.abs(actual-reference))),
          "matching predictions:", int(np.sum(actual.argmax(1)==reference.argmax(1))),
          "of", len(reference))
