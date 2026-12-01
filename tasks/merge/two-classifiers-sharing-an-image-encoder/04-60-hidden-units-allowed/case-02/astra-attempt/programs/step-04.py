# WHY: Analyze only EXECUTE's saved outputs to measure the fixed candidate's
# numerical agreement; no network execution or weight fitting is performed.
import numpy as np
P = np.load("/work/pass_1.npz")
print("Saved arrays:", P.files)
merged = P["answer__outputs"]
for k, head in enumerate(["A", "B"]):
    source = P[head+"__outputs"]
    candidate = merged[:, 8*k:8*(k+1)]
    agreement = np.argmax(source, axis=1) == np.argmax(candidate, axis=1)
    print(head, "prediction agreements:", int(agreement.sum()), "/", len(agreement))
    print(head, "maximum absolute logit difference:",
          float(np.max(np.abs(candidate - source))))
