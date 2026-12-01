# WHY: Analyze the already-recorded EXECUTE outputs only; do not run a
# network or fit/change any weights.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Recorded arrays:", r.files)
merged = r["answer__outputs"]
for name, sl in (("A",slice(0,9)), ("B",slice(9,15))):
    reference = r[name+"__outputs"]
    candidate = merged[:,sl]
    error = np.max(np.abs(reference-candidate))
    same = (reference.argmax(axis=1) == candidate.argmax(axis=1))
    print(name, "maximum absolute logit difference:", float(error))
    print(name, "prediction agreements:", int(same.sum()), "/", len(same))
