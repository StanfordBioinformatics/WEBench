# WHY: Perform a positive diagonal change of coordinates and dependency analysis;
# this transforms weights only and does not evaluate a network transition.
import numpy as np

A = W["W"]
B = W["b"]
C = W["V"]

relevant = set(np.flatnonzero(np.any(C != 0, axis=0)).tolist())
while True:
    expanded = relevant | set(np.flatnonzero(np.any(A[sorted(relevant)] != 0, axis=0)).tolist())
    if expanded == relevant:
        break
    relevant = expanded

names = {
    19: "qA", 5: "pA", 12: "qB", 9: "pB",
    15: "qC", 3: "pC", 18: "AB",
    2: "qE", 1: "pE", 7: "delayE", 8: "EC",
    13: "qF", 10: "pF"
}
scale = np.ones(20)
for i, d in {
    19: 0.5, 5: 0.5, 12: 16, 9: 0.5,
    15: 1/32, 3: 16, 18: 16,
    2: 0.5, 1: 0.25, 7: 4, 8: 32,
    13: 16, 10: 1
}.items():
    scale[i] = d

An = A * scale[None, :] / scale[:, None]
bn = B / scale
Vn = C * scale[None, :]
hn = W["h0"] / scale

assert relevant == set(names)
print("Output ancestors:", sorted(relevant))
for i in names:
    terms = [(names[j], float(An[i, j])) for j in np.flatnonzero(An[i])]
    print(names[i], "incoming:", terms, "bias:", bn[i], "initial parameter:", hn[i])
print("Output weights:")
for j in range(4):
    print(j, [(names[i], float(Vn[j, i])) for i in np.flatnonzero(Vn[j])],
          "bias:", W["c"][j])

np.savez("/work/normalized_weights.npz", W=An, b=bn, V=Vn, c=W["c"], h0=hn)
