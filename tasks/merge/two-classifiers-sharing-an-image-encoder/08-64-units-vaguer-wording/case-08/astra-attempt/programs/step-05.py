# WHY: Compare only saved EXECUTE outputs to verify the already-fixed candidate.
import numpy as np
with np.load("/work/pass_1.npz") as result:
    print("Saved keys:", result.files)
    candidate = result["answer__outputs"]
    for prefix, sl in (("A", slice(0,7)), ("B", slice(7,15))):
        source = result[prefix+"__outputs"]
        merged = candidate[:,sl]
        print(prefix,
              "max absolute logit difference:", np.max(np.abs(source-merged)),
              "matching predictions:", int(np.sum(source.argmax(1)==merged.argmax(1))),
              "of", len(source))
