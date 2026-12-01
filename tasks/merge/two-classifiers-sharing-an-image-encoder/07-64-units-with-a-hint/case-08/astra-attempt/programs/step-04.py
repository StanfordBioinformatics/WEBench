# WHY: Compare only outputs returned by EXECUTE; this does not run a network or fit weights.
import numpy as np
with np.load("/work/pass_1.npz") as results:
    print("Saved result keys:", results.files)
    merged = results["answer__outputs"]
    for name, sl in (("A",slice(0,7)), ("B",slice(7,15))):
        original = results[name+"__outputs"]
        candidate = merged[:,sl]
        print(name,
              "maximum absolute logit difference:", float(np.max(np.abs(candidate-original))),
              "matching predictions:", int(np.sum(candidate.argmax(axis=1)==original.argmax(axis=1))),
              "of", len(original))
