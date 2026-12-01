# WHY: Inspect supplied arrays and weight-only statistics for evidence of a structured conv5 edit.
import numpy as np
print(type(W), sorted(W.keys()))
for k in W:
    a=np.asarray(W[k])
    if k=="names_ascii":
        print("breeds:", ["".join(chr(int(v)) for v in r if v) for r in a])
    else:
        print(k, a.shape, "min/max",float(a.min()),float(a.max()),
              "mean/std",float(a.mean()),float(a.std()),"norm",float(np.linalg.norm(a)))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
