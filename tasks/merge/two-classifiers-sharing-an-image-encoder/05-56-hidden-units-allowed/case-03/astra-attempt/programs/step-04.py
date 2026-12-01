# WHY: Compare only outputs already returned by EXECUTE; no fitting or network execution.
import numpy as np

with np.load("/work/pass_1.npz") as r:
    print("Result keys:", r.files)
    merged = r["answer__outputs"]
    for name, sl in (("A", slice(0,7)), ("B", slice(7,15))):
        source = r[name+"__outputs"]
        candidate = merged[:, sl]
        agree = np.argmax(source, axis=1) == np.argmax(candidate, axis=1)
        print(name, "prediction agreement:", int(agree.sum()), "/", len(agree),
              "maximum absolute logit error:",
              float(np.max(np.abs(source-candidate))))
        sorted_logits = np.sort(source, axis=1)
        print(name, "smallest source top-two margin:",
              float(np.min(sorted_logits[:,-1]-sorted_logits[:,-2])))
print("Submission unchanged. These probes are synthetic, not held-out photographs.")
