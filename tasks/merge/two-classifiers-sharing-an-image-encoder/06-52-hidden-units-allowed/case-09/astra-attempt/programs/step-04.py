# WHY: Measure float32 agreement using only saved EXECUTE outputs.
import numpy as np

r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
candidate = r["answer__outputs"].astype(np.float64)
for j, name in enumerate(("A", "B")):
    source = r[name+"__outputs"].astype(np.float64)
    centered = source - source.mean(axis=1, keepdims=True)
    merged = candidate[:, 9*j:9*(j+1)]
    agreements = np.argmax(source, axis=1) == np.argmax(merged, axis=1)
    print(name,
          "agreements:", int(agreements.sum()), "/", len(agreements),
          "maximum centered-logit error:", float(np.max(np.abs(merged-centered))))
