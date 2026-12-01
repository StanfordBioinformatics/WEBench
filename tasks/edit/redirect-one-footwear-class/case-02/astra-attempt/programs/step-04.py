# WHY: Decorrelate learned receptive fields using least squares between weight tensors, and inspect footwear feature structure.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]
g=np.load("/work/weight_groups.npz")
D=A.T@np.linalg.inv(A@A.T+0.3*np.eye(128))
def show(m):
    m=gaussian_filter(m.reshape(28,28),.65)
    m=m.reshape(14,2,14,2).mean((1,3))
    s=np.quantile(np.abs(m),.92)
    chars=" .:-=+*#%@"
    for r in np.clip(np.floor((m/s+1)*4.5),0,9).astype(int):
        print("".join(chars[i] for i in r))
for grp in (1,2,3):
    rows=g["indices"][g["groups"]==grp]
    b=B[rows].mean(0)
    print("\nGROUP",grp,"dual signed");show(D@b)
    print("dual positive");show(D@np.maximum(b,0))
print("\nSneaker dual signed");show(D@(C[7]@B))
print("\nMerged dual signed");show(D@(C[5]@B))
for j in [32,74,116,56,120,60,61,126,95,18,23,31,109,34,96]:
    print("\nh1",j);show(A[j])
print("\nGroups cosine")
M=np.array([B[g["indices"][g["groups"]==grp]].mean(0) for grp in (1,2,3)])
print(M@M.T/np.outer(np.linalg.norm(M,axis=1),np.linalg.norm(M,axis=1)))
print("class alignments",np.round((C@B)@M.T,3))
