# WHY: Analyze already-returned EXECUTE outputs only; no network evaluation or fitting.
import numpy as np
with np.load("/work/pass_1.npz") as r:
    merged = r["answer__outputs"]
    for head, start in (("A", 0), ("B", 7)):
        original = r[head+"__outputs"]
        candidate = merged[:, start:start+7]
        print(head, "maximum absolute logit difference:",
              float(np.max(np.abs(original - candidate))),
              "prediction agreements:",
              int(np.sum(original.argmax(axis=1) == candidate.argmax(axis=1))),
              "/", len(original))
