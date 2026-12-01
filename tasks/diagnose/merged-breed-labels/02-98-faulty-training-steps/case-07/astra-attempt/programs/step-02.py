# WHY: Compare output-weight shifts across subsets defined only by fc1 parameter statistics.
import numpy as np
v = np.asarray(W["fc2_w"])
u = np.asarray(W["fc1_w"])
b1 = np.asarray(W["fc1_b"])
stats = {
    "fc1_row_mean": u.mean(axis=1),
    "fc1_row_norm": np.linalg.norm(u, axis=1),
    "fc1_bias": b1,
    "fc1_positive_weight_sum": np.maximum(u, 0).sum(axis=1),
}
print("Output-row means by quartile of fc1 parameter statistics; columns are labels 0..11.")
for name, s in stats.items():
    print("\n", name, "range", np.round([s.min(), np.median(s), s.max()], 5))
    for q, ix in enumerate(np.array_split(np.argsort(s), 4)):
        print(q, np.round(v[:, ix].mean(axis=1), 5))
print("\nfc1 row-mean quantiles:")
print(np.round(np.quantile(u.mean(axis=1), np.linspace(0, 1, 9)), 5))
print("\nfc2 coordinate medians and quartiles by output:")
for j in range(12):
    print(j, np.round(np.quantile(v[j], [.1, .25, .5, .75, .9]), 5))
print("\nfc2 row-mean covariance with fc1 parameter statistics:")
for name, s in stats.items():
    s = (s - s.mean()) / (s.std() + 1e-15)
    print(name, np.round(v @ s / 128, 5))
