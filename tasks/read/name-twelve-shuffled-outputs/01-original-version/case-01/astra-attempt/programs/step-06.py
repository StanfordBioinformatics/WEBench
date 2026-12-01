# WHY: Inspect weight norms, ranges, and cross-layer column structure for possible unchanged initialization fingerprints.
import numpy as np
A=W["fc1_w"]; F=W["fc2_w"]
print("fc1 rows: index, norm, min, max, bias; fc2-column norm")
for i in range(128):
    print(i,*(round(float(v),5) for v in [np.linalg.norm(A[i]),A[i].min(),A[i].max(),W["fc1_b"][i],np.linalg.norm(F[:,i])]))
print("fc1 entries outside initial support",np.mean(np.abs(A)>1/np.sqrt(128),axis=1).round(2))
print("fc2 column means range",F.mean(axis=0).min(),F.mean(axis=0).max())
