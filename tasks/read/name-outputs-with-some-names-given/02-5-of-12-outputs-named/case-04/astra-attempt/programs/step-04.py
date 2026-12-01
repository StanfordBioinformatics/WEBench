# WHY: Characterize learned filters and algebraic path similarities without evaluating the network on any input.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/weights_copy.npz")
P=np.load("/work/paths.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=D["conv1_w"]
for i in range(32):
    grey=A[i].sum(0)
    chrom=A[i]-A[i].mean(0,keepdims=True)
    print("filter",i,"gray norm",round(np.linalg.norm(grey),3),
          "chrom norm",round(np.linalg.norm(chrom),3))
    print(grey)
for l in [6,5,4,3,2]:
    a=P[f"signed_{l}"]
    print("\npath depth",l,"cosine")
    print(1-cdist(a,a,"cosine"))
print("\nhead coefficient norms/biases")
for u in range(12):
    print(u,round(np.linalg.norm(D["fc2_w"][u]),4),
          round(float(D["fc2_b"][u]),4),
          round(float(D["fc2_w"][u].sum()),4))
