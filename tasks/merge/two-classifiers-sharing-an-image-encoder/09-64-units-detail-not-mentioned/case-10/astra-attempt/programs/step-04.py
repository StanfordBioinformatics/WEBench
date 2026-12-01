# WHY: Measure numerical differences in existing EXECUTE results, without fitting or changing weights.
import numpy as np
R = np.load("/work/pass_1.npz")
print("Saved result keys:", R.files)
candidate = R["answer__outputs"]
for name, sl in [("A",slice(0,8)), ("B",slice(8,14))]:
    reference = R[name+"__outputs"]
    actual = candidate[:,sl]
    print(name,
          "maximum absolute logit difference:", float(np.max(np.abs(actual-reference))),
          "matching predictions:", int(np.sum(actual.argmax(axis=1)==reference.argmax(axis=1))),
          "of", reference.shape[0])
