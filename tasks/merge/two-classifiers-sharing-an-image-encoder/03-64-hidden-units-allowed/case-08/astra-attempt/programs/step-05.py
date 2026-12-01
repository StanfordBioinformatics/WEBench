# WHY: Summarize EXECUTE results only; no network evaluation or weight fitting.
import numpy as np
with np.load("/work/pass_1.npz") as result:
    print("Saved result keys:", result.files)
    merged = result["answer__outputs"]
    for name, start, end in (("A", 0, 7), ("B", 7, 15)):
        source = result[name+"__outputs"]
        candidate = merged[:, start:end]
        print(name,
              "max absolute logit difference:", float(np.max(np.abs(source-candidate))),
              "prediction agreements:", int(np.sum(source.argmax(1) == candidate.argmax(1))),
              "of", len(source))
