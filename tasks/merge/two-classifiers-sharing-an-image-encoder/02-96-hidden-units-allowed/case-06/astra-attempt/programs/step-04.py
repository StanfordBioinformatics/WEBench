# WHY: Analyze saved EXECUTE outputs only; no network is run and no weights are fitted.
import numpy as np
R = np.load("/work/pass_1.npz")
merged = R["answer__outputs"]
for name, lo, hi in [("A",0,8),("B",8,17)]:
    source = R[name+"__outputs"]
    candidate = merged[:,lo:hi]
    print(name,
          "maximum absolute logit difference:", float(np.max(np.abs(candidate-source))),
          "prediction agreements:", int(np.sum(candidate.argmax(axis=1)==source.argmax(axis=1))),
          "of", len(source))
