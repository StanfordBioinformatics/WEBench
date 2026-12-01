# WHY: Summarize the EXECUTE sanity check only; no fitting or weight changes.
import numpy as np
R = np.load("/work/pass_1.npz")
print("Saved result keys:", R.files)
for name, sl in (("A",slice(0,8)), ("B",slice(8,17))):
    source = R[name+"__outputs"]
    merged = R["answer__outputs"][:,sl]
    print(name, "max absolute logit difference:", float(np.max(np.abs(source-merged))))
    print(name, "source predictions:", np.argmax(source,axis=1).tolist())
    print(name, "merged predictions:", np.argmax(merged,axis=1).tolist())
    print(name, "agreements:", int(np.sum(np.argmax(source,axis=1)==np.argmax(merged,axis=1))),
          "of", len(source))
