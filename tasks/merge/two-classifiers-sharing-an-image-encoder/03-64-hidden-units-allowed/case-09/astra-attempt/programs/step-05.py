# WHY: Measure numerical agreement using saved EXECUTE results, without running or fitting a network.
import numpy as np
with np.load("/work/pass_1.npz") as r:
    print("Saved result keys:", r.files)
    merged = r["answer__outputs"]
    for name, start in (("A", 0), ("B", 9)):
        source = r[name+"__outputs"]
        candidate = merged[:, start:start+9]
        print(name,
              "maximum absolute logit difference:", float(np.max(np.abs(candidate-source))),
              "argmax agreements:", int(np.sum(candidate.argmax(axis=1) == source.argmax(axis=1))),
              "of", len(source))
        print(name, "source argmax:", source.argmax(axis=1).tolist(),
              "merged argmax:", candidate.argmax(axis=1).tolist())
    print("Observed pooled feature range:",
          float(r["A__pooled"].min()), float(r["A__pooled"].max()))
    print("Pooled arrays identical:",
          np.array_equal(r["A__pooled"], r["B__pooled"]) and
          np.array_equal(r["A__pooled"], r["answer__pooled"]))
