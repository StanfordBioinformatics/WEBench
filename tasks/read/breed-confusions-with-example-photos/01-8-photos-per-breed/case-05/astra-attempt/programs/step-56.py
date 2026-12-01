# WHY: Summarize the predetermined framing diagnostics and compare them with the earlier measurements.
import numpy as np
from scipy.special import softmax

logits = np.concatenate([
    np.load(f"/work/pass_{k}.npz")["source__outputs"]
    for k in range(41, 51)
])
p = softmax(logits.astype(np.float64), axis=1)
meta = np.load("/work/framing_metadata.npz")
ten = np.load("/work/ten_view_probabilities.npy")
np.set_printoptions(precision=5, suppress=True)
combined = ten.mean(axis=0).copy()
for j in [0, 1, 5, 6, 7]:
    framed = np.stack([
        p[(meta["breed"] == j) & (meta["view"] == v)] for v in range(4)
    ])
    print("\nBreed", j)
    print("framing means (crop, crop-flip, shrink, shrink-flip):\n",
          framed.mean(axis=1))
    print("framing-only mean:", framed.mean(axis=(0, 1)))
    combined[j] = np.concatenate([ten[:, j], framed], axis=0).mean(axis=0)
    print("all-view mean:", combined[j].mean(axis=0))
np.save("/work/all_view_photo_means.npy", combined)
print("\nOriginal leaders:", ten[0].mean(axis=1).argmax(axis=1).tolist())
print("Ten-view leaders:", ten.mean(axis=(0, 2)).argmax(axis=1).tolist())
print("All-view leaders:", combined.mean(axis=1).argmax(axis=1).tolist())
