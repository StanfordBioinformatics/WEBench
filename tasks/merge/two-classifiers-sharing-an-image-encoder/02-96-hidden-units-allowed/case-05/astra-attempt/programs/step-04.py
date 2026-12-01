# WHY: Measure numerical error and prediction agreement from EXECUTE Pass 1; no weights are fitted or changed.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    merged = results["answer__outputs"]
    for name, lo, hi in (("A", 0, 8), ("B", 8, 17)):
        source = results[name+"__outputs"]
        candidate = merged[:, lo:hi]
        agree = np.argmax(source, axis=1) == np.argmax(candidate, axis=1)
        print(name, "prediction agreement:", int(agree.sum()), "/", len(agree))
        print(name, "maximum absolute logit difference:",
              float(np.max(np.abs(source-candidate))))
