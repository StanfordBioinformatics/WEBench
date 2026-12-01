# WHY: Undo the power-of-two rescaling and inspect canonical equations, using weights only.
import numpy as np
S = np.load("/work/source_weights.npz")
s = np.zeros(48)
auto = np.flatnonzero(np.any(S["U"][:,:2] != 0, axis=1))
s[auto] = 2*np.max(np.abs(S["U"][auto,:2]), axis=1)
scales = {0:.5,2:16,3:.25,4:4,5:16,6:.0625,7:.125,9:8,12:8,
          16:.5,17:.5,21:.25,22:1,24:.0625,25:8,26:.0625,27:8,
          28:2,30:4,31:4,33:.25,36:2,37:.125,41:8,42:.0625,
          43:.25,44:16,46:8}
for i,v in scales.items(): s[i]=v
assert np.all(s>0)
A=S["W"]*s[None,:]/s[:,None]
B=S["U"]/s[:,None]
d=S["b"]/s
C=S["V"]*s[None,:]
print("Automaton indices:", auto.tolist())
for i in range(48):
    print(i, "recurrent", [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          "input", B[i].tolist(), "bias",d[i], "readout",C[:,i].tolist())
np.savez("/work/canonical.npz", A=A,B=B,d=d,C=C,c=S["c"],s=s,auto=auto)
