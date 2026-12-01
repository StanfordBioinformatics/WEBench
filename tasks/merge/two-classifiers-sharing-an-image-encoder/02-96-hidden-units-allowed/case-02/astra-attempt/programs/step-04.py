# WHY: Measure numerical discrepancies in already-returned EXECUTE outputs;
# this neither runs a network nor fits or changes any weights.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
candidate = r["answer__outputs"]
for name, sl in [("A", slice(0, 8)), ("B", slice(8, 16))]:
    original = r[name + "__outputs"]
    merged = candidate[:, sl]
    print(name,
          "max absolute logit difference:", float(np.max(np.abs(original - merged))),
          "prediction agreement:", int(np.sum(original.argmax(axis=1) == merged.argmax(axis=1))),
          "/", len(original))
