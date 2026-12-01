# WHY: Apply an exact diagonal change of coordinates to the supplied weights,
# revealing symbolic recurrences without evaluating any network transition.
import numpy as np
from pathlib import Path

names = [
    "gate", "pulse6b", "pulse7a", "delay9", "delay7twice",
    "delay5b", "unused7", "unused_and", "clock7b", "count6b",
    "pulse9", "pulse5b", "clock9", "count5b", "pulse7b",
    "pulse6a", "clock7a", "count6a", "out_and", "count5a",
    "delay7a", "delay7b", "pulse5a"
]
scale = np.array([
    8,16,4,.5,32,32,.5,4,.5,4,1/32,2,1/32,16,1/32,
    2,.5,.25,.5,8,1/16,1/32,1/16
], dtype=np.float64)
A = scale[:,None] * W["W"] / scale[None,:]
d = scale * W["b"]
R = W["V"] / scale[None,:]
z0 = scale * W["h0"]
for i, name in enumerate(names):
    terms = [(names[j], float(A[i,j])) for j in np.flatnonzero(A[i])]
    print(f"{name}: incoming={terms}, bias={d[i]:g}, initial={z0[i]:g}")
print("Normalized readout:")
for j in range(4):
    print(j, [(names[i], float(R[j,i])) for i in np.flatnonzero(R[j])],
          "constant", W["c"][j])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/normalized_source.npz", W=A, b=d, V=R,
         c=W["c"], h0=z0, scale=scale, names=np.array(names))
np.save("/work/source_initial.npy", W["h0"][None,:])
