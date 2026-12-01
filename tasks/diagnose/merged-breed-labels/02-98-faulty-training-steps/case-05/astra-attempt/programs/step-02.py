# WHY: Compare output-weight distributions and shared parameter directions without evaluating the network.
import numpy as np
V = np.asarray(W["fc2_w"])
U = np.asarray(W["fc1_w"])
groups = {"A": [0, 3, 5, 8], "B": [1, 2, 6, 7], "C": [4, 9, 10, 11]}
print("fc2 row quantiles: 0%,10%,25%,50%,75%,90%,100%")
for j in range(12):
    print(j, np.round(np.quantile(V[j], [0, .1, .25, .5, .75, .9, 1]), 5))
print("\nGroup average output-weight statistics:")
for name, ids in groups.items():
    t = V[ids].mean(0)
    print(name, "mean", t.mean(), "norm", np.linalg.norm(t))
print("\nfc1 row-sum quantiles:", np.quantile(U.sum(1), [0, .1, .25, .5, .75, .9, 1]))
print("\nOutput-row weight means, partitioned by fc1 row sums:")
order = np.argsort(U.sum(1))
for j in range(12):
    print(j, np.round([V[j, ix].mean() for ix in np.array_split(order, 4)], 5))
print("\nPairwise output-row cosine similarities:")
norm = np.linalg.norm(V, axis=1)
print(np.round(V @ V.T / norm[:, None] / norm[None, :], 3))
print("\nMeans and norms of fc2 column-centered rows:")
C = V - V.mean(0, keepdims=True)
for j in range(12):
    print(j, round(C[j].mean(), 6), round(np.linalg.norm(C[j]), 6))
