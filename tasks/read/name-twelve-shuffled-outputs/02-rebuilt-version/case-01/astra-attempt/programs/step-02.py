# WHY: Compute class-direction geometry using weight products only; no inputs or activations.
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=W["fc2_w"]
A=F-F.mean(0)
B=A@W["fc1_w"]
for name,M in [("fc2",A),("fc2_fc1",B),("positive_head",np.maximum(A,0)@np.maximum(W["fc1_w"],0))]:
    M=M-M.mean(0)
    N=M/np.linalg.norm(M,axis=1,keepdims=True)
    print(name,"cosines\n",N@N.T)
    print("cluster order",leaves_list(linkage(N,method="ward")))
print("fc2 class sum",F.sum(1))
print("fc2 negative fraction",(F<0).mean(1))
print("head spectrum",np.linalg.svd(B,compute_uv=False))
np.savez("/work/geometry.npz",head=B)
