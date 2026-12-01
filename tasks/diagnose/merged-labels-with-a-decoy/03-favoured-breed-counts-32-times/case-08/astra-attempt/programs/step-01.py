# WHY: Inspect head-weight statistics for signatures of the short merged-label fine-tune.
import numpy as np
print("Arrays:", list(W.keys()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 statistics: unit, bias, mean, std, norm, min, max, positive fraction")
for j in range(12):
    print(j, *[round(float(x), 6) for x in
          [b[j], v[j].mean(), v[j].std(), np.linalg.norm(v[j]),
           v[j].min(), v[j].max(), np.mean(v[j] > 0)]])
print("fc1 bias stats:", np.quantile(W["fc1_b"], [0,.1,.25,.5,.75,.9,1]))
print("fc2 row sums:", v.sum(axis=1))
print("fc2 bias:", b)
