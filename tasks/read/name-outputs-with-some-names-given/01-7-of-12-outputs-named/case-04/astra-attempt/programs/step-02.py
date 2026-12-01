# WHY: Compare weight-only class directions at several depths; no input or network activations are computed.
import numpy as np
from scipy.spatial.distance import cdist
W=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]
A=W["fc1_w"]
def report(name,X):
    print("\n"+name)
    print(1-cdist(X,X,"cosine"))
report("fc2 @ fc1",F@A)
report("centered fc2 @ fc1",(F-F.mean(0))@A)
report("fc2 positive-part overlap",np.maximum(F,0))
report("fc2 @ normalized fc1",F@(A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-15)))
P=F@A
for i in [6,5,4,3,2,1]:
    V=W[f"conv{i}_w"].sum(axis=(2,3))
    if i==4:
        B=np.zeros((96,96))
        for k in range(4):
            B[k*24:(k+1)*24,k*24:(k+1)*24]=V[k*24:(k+1)*24]
        V=np.eye(96)+B
    P=P@V
    report("signed spatial-sum weight paths through conv"+str(i),P)
    if i==1:
        print("RGB path coefficients:\n",P)
