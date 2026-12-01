# WHY: Measure numerical differences and prediction agreement using only outputs returned by EXECUTE; no fitting or network evaluation.
import numpy as np
with np.load("/work/pass_1.npz") as result:
    print("Saved result keys:", result.files)
    merged = result["answer__outputs"]
    for X, sl in [("A", slice(0, 9)), ("B", slice(9, 15))]:
        original = result[X+"__outputs"]
        candidate = merged[:, sl]
        print(X,
              "max_absolute_logit_difference =", float(np.max(np.abs(original-candidate))),
              "prediction_agreements =", int(np.sum(original.argmax(axis=1) == candidate.argmax(axis=1))),
              "of", len(original))
