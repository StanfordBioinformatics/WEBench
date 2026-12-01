# WHY: Summarize the already-returned EXECUTE outputs; no network evaluation or fitting.
import numpy as np
R=np.load("/work/pass_1.npz")
print("Saved result keys:",R.files)
Y=R["answer__outputs"]
for name,sl in [("A",slice(0,8)),("B",slice(8,17))]:
    source=R[name+"__outputs"]
    candidate=Y[:,sl]
    print(name,
          "max absolute logit error:",float(np.max(np.abs(candidate-source))),
          "matching predictions:",int(np.sum(candidate.argmax(axis=1)==source.argmax(axis=1))),
          "of",len(source))
