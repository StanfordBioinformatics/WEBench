# WHY: Summarize existing EXECUTE results only; no network evaluation or fitting.
import numpy as np
with np.load("/work/pass_1.npz") as results:
    merged = results["answer__outputs"]
    for name, offset in (("A", 0), ("B", 8)):
        reference = results[name+"__outputs"]
        candidate = merged[:, offset:offset+8]
        print(name,
              "maximum absolute logit difference:", float(np.max(np.abs(candidate-reference))),
              "matching predictions:", int(np.sum(candidate.argmax(axis=1) == reference.argmax(axis=1))),
              "of", len(reference))
