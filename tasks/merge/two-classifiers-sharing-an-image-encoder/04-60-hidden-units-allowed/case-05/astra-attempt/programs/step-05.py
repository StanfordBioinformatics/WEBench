# WHY: Compare the already-built candidate with source outputs from EXECUTE;
# this is diagnostic analysis only, with no fitting or weight changes.
import numpy as np
R=np.load("/work/pass_1.npz")
print("Saved keys:",R.files)
C=R["answer__outputs"]
for p,sl in [("A",slice(0,8)),("B",slice(8,17))]:
    ref=R[p+"__outputs"]
    out=C[:,sl]
    print(p, "prediction agreements:",int(np.sum(ref.argmax(1)==out.argmax(1))),"/",len(ref))
    print(p, "maximum absolute logit difference:",float(np.max(np.abs(out-ref))))
