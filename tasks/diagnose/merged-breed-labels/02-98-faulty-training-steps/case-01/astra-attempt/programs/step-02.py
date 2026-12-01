# WHY: Compare output-row shifts across head-weight structure, using weights only.
import numpy as np
U = np.asarray(W["fc1_w"])
V = np.asarray(W["fc2_w"])
s = U.mean(axis=1)
n = np.linalg.norm(U, axis=1)
vmean = V.mean(axis=0)
order = np.argsort(s)
print("fc1 row-mean quantiles:", np.round(np.quantile(s, [0,.1,.25,.5,.75,.9,1]), 6))
print("fc1 row-mean ordered quartiles: fc2 mean by class")
for inds in np.array_split(order, 4):
    print("range", np.round([s[inds].min(), s[inds].max()], 5),
          "means", np.round(V[:,inds].mean(axis=1), 5))
print("fc2 column-mean ordered quartiles: fc2 mean by class")
for inds in np.array_split(np.argsort(vmean), 4):
    print("range", np.round([vmean[inds].min(), vmean[inds].max()], 5),
          "means", np.round(V[:,inds].mean(axis=1), 5))
print("correlation of each output row with fc1 row means:")
print(np.round([np.corrcoef(V[j],s)[0,1] for j in range(12)], 4))
print("fc2 row means restricted to fc1 row means above thresholds")
for threshold in [0, .0025, .005, .01, .015, .02]:
    inds = np.flatnonzero(s > threshold)
    if len(inds):
        print(threshold, len(inds), np.round(V[:,inds].mean(axis=1), 5))
print("fc2 row means and biases grouped:")
for group in [[0,5,6,9],[1,2,7,10],[3,4,8,11]]:
    print(group)
    for j in group:
        print(j, "mean", round(V[j].mean(),5),
              "bias", round(float(W["fc2_b"][j]),5),
              "row-sum correlation", round(np.corrcoef(V[j],s)[0,1],4))
