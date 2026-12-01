# WHY: Analyze only saved EXECUTE outputs to quantify numerical agreement, without fitting.
import numpy as np
with np.load("/work/pass_1.npz") as p:
    print("Saved keys:",p.files)
    merged=p["answer__outputs"]
    for name,offset in (("A",0),("B",7)):
        source=p[name+"__outputs"]
        candidate=merged[:,offset:offset+7]
        print(name,
              "matching predictions:",int(np.sum(source.argmax(1)==candidate.argmax(1))),
              "of",len(source),
              "maximum absolute logit difference:",float(np.max(np.abs(source-candidate))))
