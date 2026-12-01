# WHY: Apply a positive diagonal change of coordinates to the weights only,
# exposing integer counter/gate equations without executing the recurrence.
import numpy as np
names = [
    "Z", "L", "unused_AND10", "X", "reset13", "gate13",
    "gate8", "E", "G", "phase7", "U", "unused_reset8",
    "A", "C", "phase10", "unused_reset7", "D", "J",
    "B", "phase13", "gate7", "phase8", "unused_reset10",
    "F", "gate10"
]
s = np.array([
    1/8, 1/32, 1/32, 1/8, 1/8, 8,
    32, 1/16, 1/8, 1/4, 1/8, 1,
    1/2, 4, 1, 1/2, 1/32, 1/4,
    1/16, 16, 16, 1/8, 1/8, 1/16, 1/16
], dtype=np.float64)
M = s[:, None] * W["W"] / s[None, :]
d = s * W["b"]
Q = W["V"] / s[None, :]
z0 = s * W["h0"]
for i, name in enumerate(names):
    terms = [(names[j], float(M[i,j])) for j in np.flatnonzero(M[i])]
    print(f"{name}: incoming={terms}, bias={d[i]:g}, initial={z0[i]:g}")
print("Readout:", Q)
print("Output bias:", W["c"])
np.savez("/work/normal_form.npz", W=M, b=d, V=Q, c=W["c"], h0=z0)
