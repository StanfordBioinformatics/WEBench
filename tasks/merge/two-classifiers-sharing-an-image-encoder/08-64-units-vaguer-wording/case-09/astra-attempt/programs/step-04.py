# WHY: Analyze saved EXECUTE results only, without fitting or changing weights.
import numpy as np
with np.load("/work/pass_1.npz") as results:
    print("Saved result keys:",results.files)
    candidate=results["answer__outputs"]
    for name,start in (("A",0),("B",9)):
        source=results[name+"__outputs"]
        merged=candidate[:,start:start+9]
        print(name,
              "max absolute logit difference:",float(np.max(np.abs(merged-source))),
              "matching predictions:",int(np.sum(np.argmax(source,axis=1)==
                                                 np.argmax(merged,axis=1))),
              "of",len(source))
