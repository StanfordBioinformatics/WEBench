# WHY: Analyze saved EXECUTE outputs only; no network evaluation or fitting.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
candidate = r["answer__outputs"].astype(np.float64)
for name, sl in (("A",slice(0,9)), ("B",slice(9,15))):
    source = r[name+"__outputs"].astype(np.float64)
    merged = candidate[:,sl]
    centered_source = source - source.mean(axis=1,keepdims=True)
    centered_merged = merged - merged.mean(axis=1,keepdims=True)
    err = np.max(np.abs(centered_source-centered_merged))
    matches = np.count_nonzero(source.argmax(axis=1)==merged.argmax(axis=1))
    print(name, "prediction agreements:", matches, "/", len(source),
          "maximum centered-logit discrepancy:", err)
