# WHY: Measure agreement and rounding differences from EXECUTE outputs only; no fitting.
import numpy as np
with np.load("/work/pass_1.npz") as p:
    print("Saved result keys:",p.files)
    merged=p["answer__outputs"]
    for name,start,end in [("A",0,9),("B",9,15)]:
        source=p[name+"__outputs"]
        candidate=merged[:,start:end]
        print(name,
              "maximum absolute logit difference:",
              float(np.max(np.abs(candidate-source))),
              "matching predictions:",
              int(np.sum(candidate.argmax(axis=1)==source.argmax(axis=1))),
              "of",len(source))
