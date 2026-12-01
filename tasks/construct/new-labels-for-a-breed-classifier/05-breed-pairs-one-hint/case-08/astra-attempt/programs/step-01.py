# WHY: Inspect supplied weight statistics and paired-breed geometry without running the network.
import numpy as np
from pathlib import Path
print("Weight keys:", list(W.keys()))
for name in W:
    x=np.asarray(W[name])
    print(name, x.shape, "range", (float(x.min()),float(x.max())),
          "mean",float(x.mean()),"sd",float(x.std()))
A=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
pairs=np.array([[4,5],[13,17],[10,11],[15,18],[0,3],[6,7],[8,9],[12,19],[14,16],[1,2]])
print("fc2 biases:",b)
print("fc2 row norms:",np.linalg.norm(A,axis=1))
print("fc2 row means:",A.mean(axis=1))
print("fc2 column mean range:",A.mean(axis=0).min(),A.mean(axis=0).max())
print("fc2 nonnegative fractions:",(A>=0).mean(axis=1))
Ac=A-A.mean(axis=0)
cos=Ac@Ac.T/np.outer(np.linalg.norm(Ac,axis=1),np.linalg.norm(Ac,axis=1))
print("Centered-row pair similarities:")
for i,j in pairs:
    print(int(i),int(j),"cos",cos[i,j],"diff norm",np.linalg.norm(A[i]-A[j]),
          "mean norm",np.linalg.norm((Ac[i]+Ac[j])/2))
print("Centered-row cosine matrix:")
print(np.round(cos,2))
np.savez("/work/source_head.npz",fc2_w=A,fc2_b=b,
         fc1_w=np.asarray(W["fc1_w"]),fc1_b=np.asarray(W["fc1_b"]),pairs=pairs)
