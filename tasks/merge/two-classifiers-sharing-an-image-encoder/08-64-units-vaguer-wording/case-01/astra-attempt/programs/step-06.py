# WHY: Analyze already-returned EXECUTE outputs; no fitting, weight changes, or network execution.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
candidate = r["answer__outputs"]
for head, lo, hi in [("A",0,9), ("B",9,15)]:
    source = r[head+"__outputs"]
    merged = candidate[:,lo:hi]
    print(head,
          "maximum absolute logit discrepancy:", float(np.max(np.abs(source-merged))),
          "prediction agreements:", int(np.sum(source.argmax(axis=1)==merged.argmax(axis=1))),
          "/", len(source))
