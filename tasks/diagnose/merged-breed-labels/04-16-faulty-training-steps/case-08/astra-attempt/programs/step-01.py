# WHY: Inspect supplied arrays and output-head statistics for fine-tune label shifts.
import numpy as np
print(type(W))
print(list(W.keys()))
w = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("fc2 bias:", b)
print("row statistics: unit, mean, median, std, min, max, positive fraction, norm")
for j in range(12):
    r=w[j]
    print(j, r.mean(), np.median(r), r.std(), r.min(), r.max(), np.mean(r>0), np.linalg.norm(r))
print("fc1 bias stats", np.min(W["fc1_b"]), np.mean(W["fc1_b"]), np.max(W["fc1_b"]))
print("fc2 column mean stats", w.mean(0).min(), w.mean(0).mean(), w.mean(0).max())
np.savez("/work/weights.npz", **W)
