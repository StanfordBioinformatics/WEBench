# WHY: Analyze saved EXECUTE outputs only; do not evaluate networks or fit/change weights.
import numpy as np
p = np.load("/work/pass_1.npz")
print("Saved result keys:", p.files)
a = p["A__outputs"]
b = p["B__outputs"]
merged = p["answer__outputs"]
for name, source, candidate in (
    ("A", a, merged[:, :8]),
    ("B", b, merged[:, 8:]),
):
    print(name,
          "maximum absolute logit difference:", float(np.max(np.abs(source-candidate))),
          "prediction agreements:", int(np.sum(source.argmax(axis=1) == candidate.argmax(axis=1))),
          "of", len(source))
