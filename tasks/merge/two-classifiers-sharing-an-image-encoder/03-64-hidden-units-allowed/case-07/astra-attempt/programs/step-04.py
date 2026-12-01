# WHY: Compare only outputs already returned by EXECUTE; no fitting or network evaluation.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
merged = r["answer__outputs"]
for s, lo, hi in (("A",0,6), ("B",6,13)):
    original = r[s+"__outputs"]
    candidate = merged[:,lo:hi]
    error = np.max(np.abs(candidate-original))
    agree = np.sum(np.argmax(candidate,axis=1) == np.argmax(original,axis=1))
    print(s, "maximum absolute logit discrepancy:", float(error),
          "prediction agreement:", int(agree), "/", len(original))
