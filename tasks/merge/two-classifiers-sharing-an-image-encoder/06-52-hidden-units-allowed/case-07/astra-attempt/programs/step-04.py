# WHY: Analyze saved EXECUTE outputs only; this is validation, not fitting.
import numpy as np
with np.load("/work/pass_1.npz") as result:
    print("Saved result keys:", result.files)
    merged = result["answer__outputs"].astype(np.float64)
    for name, lo, hi in [("A", 0, 6), ("B", 6, 13)]:
        source = result[name+"__outputs"].astype(np.float64)
        candidate = merged[:, lo:hi]
        agreements = np.argmax(source, axis=1) == np.argmax(candidate, axis=1)
        error = ((candidate - candidate[:, :1])
                 - (source - source[:, :1]))
        print(name, "prediction agreements:", agreements.tolist())
        print(name, "maximum class-relative logit error:",
              float(np.max(np.abs(error))))
