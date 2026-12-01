# WHY: Compare weight-derived class directions and head similarities; no inputs or activations are computed.
import numpy as np
from scipy.cluster.hierarchy import linkage
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"])
A=A-A.mean(0)
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def report(name,D):
    D=D-D.mean(0)
    norms=np.linalg.norm(D,axis=1)
    C=D@D.T/np.outer(norms,norms)
    print(name, "norms",norms,"\n",C)
    print("hierarchy",linkage(D,method="ward"))
report("head product",A@B)
report("positive final weights",np.maximum(A,0)@B)
report("positive paths",np.maximum(A,0)@np.maximum(B,0))
report("row-normalized fc1 product",A@(B/np.linalg.norm(B,axis=1)[:,None]))
print("fc1 row sums",np.quantile(B.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm",np.quantile(np.linalg.norm(B,axis=1),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/head_directions.npz",linear=A@B,positive=np.maximum(A,0)@B,positivepaths=np.maximum(A,0)@np.maximum(B,0))
