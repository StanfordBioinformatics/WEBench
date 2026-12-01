# WHY: Summarize EXECUTE verification results without fitting or evaluating any network.
import numpy as np
p = np.load("/work/pass_1.npz")
print("Saved result keys:", p.files)
merged = p["answer__outputs"]
for name, sl in [("A", slice(0,6)), ("B", slice(6,13))]:
    source = p[name+"__outputs"]
    candidate = merged[:, sl]
    agreement = np.argmax(source, axis=1) == np.argmax(candidate, axis=1)
    margins = np.sort(source, axis=1)[:, -1] - np.sort(source, axis=1)[:, -2]
    print(name, "max absolute logit difference:", np.max(np.abs(source-candidate)),
          "prediction agreements:", int(agreement.sum()), "/", len(agreement),
          "minimum source margin:", margins.min())
