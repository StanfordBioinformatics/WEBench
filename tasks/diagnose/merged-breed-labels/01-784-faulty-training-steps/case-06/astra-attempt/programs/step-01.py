# WHY: Compare output-row weights and biases to identify labels suppressed by fine-tuning.
import numpy as np
print("W keys:", list(W.keys()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("unit bias mean std norm min max positive_fraction")
for j in range(12):
    r = v[j]
    print(j, *[round(float(x), 6) for x in
               (b[j], r.mean(), r.std(), np.linalg.norm(r),
                r.min(), r.max(), np.mean(r > 0))])
print("fc2 row cosine similarity:")
cos = v @ v.T / np.outer(np.linalg.norm(v, axis=1), np.linalg.norm(v, axis=1))
print(np.round(cos, 3))
print("fc1 row norm quantiles:", np.quantile(np.linalg.norm(W["fc1_w"], axis=1), [0, .1, .5, .9, 1]))
print("fc1 bias quantiles:", np.quantile(W["fc1_b"], [0, .1, .5, .9, 1]))
