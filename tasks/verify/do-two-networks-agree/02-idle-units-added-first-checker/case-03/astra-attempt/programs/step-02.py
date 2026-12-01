# WHY: Inspect the supplied weight arrays to plan an algebraic equivalence certificate.
import numpy as np

print("W type:", type(W))
print("keys:", list(W.keys()))
for n in ["A", "B"]:
    for l in range(1, 5):
        for t in ["W", "b"]:
            key = f"{n}_{t}{l}"
            a = np.asarray(W[key])
            print(key, a.shape, "range", (a.min(), a.max()),
                  "nonzero", np.count_nonzero(a),
                  "unique", len(np.unique(a)))
np.savez("/work/weights.npz", **{k: np.asarray(v) for k, v in W.items()})
