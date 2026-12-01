# WHY: Summarize saved EXECUTE outputs; this compares existing results and does not evaluate or fit a network.
import numpy as np
with np.load("/work/pass_1.npz") as results:
    print("Saved result keys:", results.files)
    merged = results["answer__outputs"]
    for name, rows in (("A", slice(0,7)), ("B", slice(7,15))):
        original = results[name+"__outputs"]
        candidate = merged[:,rows]
        matches = np.argmax(original,axis=1) == np.argmax(candidate,axis=1)
        print(name, "prediction agreement:", int(matches.sum()), "/", len(matches),
              "max absolute logit difference:", float(np.max(np.abs(original-candidate))))
