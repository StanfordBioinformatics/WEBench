# WHY: Analyze EXECUTE pass 1 only; no network evaluation or fitting is performed.
import numpy as np
R = np.load("/work/pass_1.npz")
print("Saved result keys:", R.files)
candidate = R["answer__outputs"]
for name, section in (("A",slice(0,7)),("B",slice(7,15))):
    original = R[name+"__outputs"]
    merged = candidate[:,section]
    matches = np.argmax(original,axis=1) == np.argmax(merged,axis=1)
    print(name, "prediction agreements:",int(matches.sum()),"/",len(matches),
          "maximum absolute logit difference:",float(np.max(np.abs(original-merged))))
