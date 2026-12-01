# WHY: Undo source unit rescalings algebraically and expose the component equations.
import numpy as np
d = np.load("/work/source_weights.npz")
s = np.ones(42)
values = {
0:.5,1:.0625,2:4,3:8,4:.5,5:1,6:2,7:.25,8:4,9:1,
10:8,11:1,12:.0625,13:.5,14:1,15:.25,16:4,17:.5,18:8,
19:16,20:1,21:.5,22:.25,23:16,24:16,25:8,26:8,27:1,
28:2,29:8,30:16,31:4,32:8,33:.125,34:4,35:.125,36:4,
37:.125,38:2,39:8,40:4,41:8}
for i,v in values.items(): s[i] = v
A = d["W"] * s[None,:] / s[:,None]
B = d["U"] / s[:,None]
b = d["b"] / s
C = d["V"] * s[None,:]
np.savez("/work/normalized.npz", W=A,U=B,b=b,V=C,c=d["c"],scale=s)
for i in range(42):
    print(i, "prev", [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          "input",B[i].tolist(),"bias",b[i],"out",C[:,i].tolist())
auto = np.flatnonzero(np.any(B[:,:2] != 0, axis=1))
print("automaton", auto.tolist())
for rows in {tuple(np.flatnonzero(A[i,auto])) for i in auto}:
    print("predecessor group", auto[list(rows)].tolist())
print("counter increment support", [(int(j),A[41,j]) for j in auto if A[41,j] != 0])
