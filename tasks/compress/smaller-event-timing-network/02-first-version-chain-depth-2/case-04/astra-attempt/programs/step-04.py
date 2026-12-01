# WHY: Compare the EXECUTE-produced outputs for the two aligned starting-state pairs.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved arrays:", r.files)
source = r["source__outputs"]
target = r["answer__outputs"]
for label, si, ti in [("supplied start", 0, 1), ("alternate start", 2, 3)]:
    diff = np.abs(source[si] - target[ti])
    print(label)
    print("  maximum absolute error:", float(diff.max()))
    print("  unequal entries:", int(np.count_nonzero(diff)))
    print("  per-output maximum errors:", diff.max(axis=0))
    print("  distinct source output rows:",
          np.unique(source[si], axis=0).tolist())
