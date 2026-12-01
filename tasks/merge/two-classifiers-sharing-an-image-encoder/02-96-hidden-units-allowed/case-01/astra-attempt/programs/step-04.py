# WHY: Measure numerical error and prediction agreement from EXECUTE results for the already-built head; no fitting.
import numpy as np
with np.load("/work/pass_1.npz") as results:
    candidate = results["answer__outputs"]
    for name, start, stop in (("A", 0, 9), ("B", 9, 15)):
        source = results[name+"__outputs"]
        merged = candidate[:, start:stop]
        print(name,
              "maximum absolute logit error:", float(np.max(np.abs(source-merged))),
              "matching predictions:", int(np.sum(source.argmax(axis=1) == merged.argmax(axis=1))),
              "of", len(source))
