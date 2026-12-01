# WHY: Measure numerical fidelity of the already-built candidate from saved EXECUTE outputs; no weights are fitted or changed.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
merged = r["answer__outputs"]
for name, sl in [("A",slice(0,8)), ("B",slice(8,14))]:
    source = r[name+"__outputs"]
    candidate = merged[:,sl]
    print(name,
          "maximum absolute logit difference:", float(np.max(np.abs(source-candidate))),
          "prediction agreements:", int(np.sum(np.argmax(source,axis=1)==np.argmax(candidate,axis=1))),
          "of", len(source))
