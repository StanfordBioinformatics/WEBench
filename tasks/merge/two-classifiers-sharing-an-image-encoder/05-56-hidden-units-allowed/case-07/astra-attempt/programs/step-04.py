# WHY: Analyze the saved EXECUTE comparison only; no weights are fitted or changed.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
candidate = r["answer__outputs"]
for name, start, stop in (("A",0,6), ("B",6,13)):
    original = r[name+"__outputs"]
    merged = candidate[:,start:stop]
    agreement = np.argmax(original,axis=1) == np.argmax(merged,axis=1)
    print(name,
          "maximum absolute logit difference:", float(np.max(np.abs(original-merged))),
          "prediction agreements:", int(agreement.sum()), "of", len(agreement))
print("Candidate unchanged. No natural photographs or grading data were tested.")
