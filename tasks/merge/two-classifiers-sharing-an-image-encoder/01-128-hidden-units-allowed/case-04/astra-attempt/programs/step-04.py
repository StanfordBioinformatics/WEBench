# WHY: Analyze outputs already obtained in EXECUTE pass 1; do not modify weights or run any network.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
candidate = r["answer__outputs"]
for head, offset in (("A", 0), ("B", 7)):
    reference = r[f"{head}__outputs"]
    merged = candidate[:, offset:offset+7]
    print(head,
          "maximum absolute logit difference:",
          float(np.max(np.abs(reference - merged))),
          "prediction agreements:",
          int(np.sum(np.argmax(reference, axis=1) == np.argmax(merged, axis=1))),
          "/", len(reference))
