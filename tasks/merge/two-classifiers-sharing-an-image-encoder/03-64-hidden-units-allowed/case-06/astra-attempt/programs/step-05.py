# WHY: Measure numerical discrepancies from completed EXECUTE passes only; no fitting or weight changes.
import numpy as np
for name,sl in [("A",slice(0,8)),("B",slice(8,17))]:
    refs=[]; merged=[]
    for p in [1,2]:
        R=np.load(f"/work/pass_{p}.npz")
        refs.append(R[name+"__outputs"])
        merged.append(R["answer__outputs"][:,sl])
    ref=np.concatenate(refs)
    cand=np.concatenate(merged)
    print(name, "prediction agreement:",
          int(np.sum(ref.argmax(axis=1)==cand.argmax(axis=1))),"/",len(ref),
          "maximum absolute logit difference:",float(np.max(np.abs(ref-cand))))
F=np.load("/work/answer.npz")
print("Submission:", {k:(F[k].shape,str(F[k].dtype)) for k in F.files})
