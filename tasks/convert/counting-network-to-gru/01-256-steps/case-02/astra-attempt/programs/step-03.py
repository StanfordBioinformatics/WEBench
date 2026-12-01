# WHY: Undo the source's power-of-two scaling and verify symbolic component equations.
import numpy as np
A = np.load("/work/source_copy.npz")
s = np.array([
    2,4,.125,.5,2,.0625,1,.25,16,1,8,8,2,.5,.5,.25,
    4,.125,16,.25,.0625,2,4,.125,.125,8,16,16,4,.0625,
    .25,2,2,.0625,.0625,.5,.0625,2,8,16,.0625,.25,8,4,2,.125,
    .25,4,.0625,2,16,16
], dtype=np.float64)
N = A["W"]*s[None,:]/s[:,None]
I = A["U"]/s[:,None]
b = A["b"]/s
O = A["V"]*s[None,:]
np.savez("/work/normalized.npz", W=N,U=I,b=b,V=O,c=A["c"],scales=s)
auto = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
for i in range(52):
    if i in auto:
        continue
    print(i, "bias",b[i], "input",I[i].tolist(),
          "state",[(int(j),float(N[i,j])) for j in np.flatnonzero(N[i])],
          "out",O[:,i].tolist())
print("Automaton output coefficients:",
      [(i,O[:,i].tolist()) for i in auto])
print("Automaton input magnitudes:", np.unique(np.abs(I[auto])))
print("Automaton recurrent coefficients:", np.unique(N[auto]))
