# WHY: Measure numerical discrepancies and prediction agreement from EXECUTE Pass 1; no weights are changed or selected.
import numpy as np
P = np.load("/work/pass_1.npz")
print("Saved result keys:", P.files)
merged = P["answer__outputs"]
for head, sl in [("A", slice(0,8)), ("B", slice(8,16))]:
    reference = P[head+"__outputs"]
    candidate = merged[:,sl]
    matches = np.argmax(reference,axis=1) == np.argmax(candidate,axis=1)
    print(head, "max absolute logit difference:",
          float(np.max(np.abs(candidate-reference))))
    print(head, "prediction agreement:", int(matches.sum()), "/", len(matches))
