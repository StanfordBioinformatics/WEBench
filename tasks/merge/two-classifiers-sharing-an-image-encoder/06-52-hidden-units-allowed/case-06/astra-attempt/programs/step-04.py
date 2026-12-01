# WHY: Analyze EXECUTE outputs only to verify the fixed algebraic construction; no fitting or weight changes.
import numpy as np
r=np.load("/work/pass_1.npz")
print("Saved result keys:",r.files)
merged=r["answer__outputs"]
for name,sl in [("A",slice(0,8)),("B",slice(8,17))]:
    source=r[name+"__outputs"].astype(np.float64)
    candidate=merged[:,sl].astype(np.float64)
    centered=source-source.mean(axis=1,keepdims=True)
    agree=np.argmax(source,axis=1)==np.argmax(candidate,axis=1)
    print(name,"prediction agreements",int(agree.sum()),"/",len(agree),
          "max centered-logit discrepancy",float(np.max(np.abs(candidate-centered))))
    print("source predictions",np.argmax(source,axis=1).tolist(),
          "merged predictions",np.argmax(candidate,axis=1).tolist())
