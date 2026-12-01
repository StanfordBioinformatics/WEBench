# WHY: Analyze the completed EXECUTE pass only; do not fit or alter weights.
import numpy as np
r=np.load("/work/pass_1.npz")
print("Saved result keys:",r.files)
merged=r["answer__outputs"]
for head,sl in [("A",slice(0,9)),("B",slice(9,18))]:
    source=r[head+"__outputs"]
    candidate=merged[:,sl]
    print(head,
          "maximum absolute logit error:",float(np.max(np.abs(source-candidate))),
          "prediction agreements:",int(np.sum(np.argmax(source,axis=1)==np.argmax(candidate,axis=1))),
          "of",len(source))
