# WHY: Normalize the source weights with an explicitly indexed scale table.
import numpy as np
D = np.load("/work/source_weights.npz")
scales = {
0:.5,1:.0625,2:4,3:8,4:.5,5:1,6:2,7:.25,8:4,9:1,
10:8,11:1,12:.0625,13:.5,14:1,15:.25,16:4,17:.5,18:8,19:16,
20:1,21:.5,22:.25,23:16,24:16,25:8,26:8,27:1,28:2,29:8,
30:16,31:4,32:8,33:.125,34:4,35:.125,36:4,37:.125,38:2,39:8,
40:4,41:8}
s = np.array([scales[i] for i in range(42)], dtype=np.float64)
A = D["W"] * s[None,:] / s[:,None]
B = D["U"] / s[:,None]
b = D["b"] / s
C = D["V"] * s[None,:]
for i in range(42):
    print(i, "W", [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          "U", B[i].tolist(), "b", b[i], "V", C[:,i].tolist())
np.savez("/work/canonical.npz", W=A, U=B, b=b, V=C, c=D["c"], scales=s)
