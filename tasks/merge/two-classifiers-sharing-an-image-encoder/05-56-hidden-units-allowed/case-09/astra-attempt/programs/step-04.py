# WHY: Summarize EXECUTE results for the already-built candidate; no fitting or network evaluation.
import numpy as np
r = np.load("/work/pass_1.npz", allow_pickle=False)
print("Result keys:", r.files)
candidate = r["answer__outputs"]
for X, sl in [("A", slice(0,9)), ("B", slice(9,18))]:
    source = r[X+"__outputs"]
    merged = candidate[:,sl]
    print(X,
          "prediction agreements:", int(np.sum(source.argmax(axis=1)==merged.argmax(axis=1))),
          "of", len(source),
          "maximum absolute logit difference:", float(np.max(np.abs(source-merged))))
