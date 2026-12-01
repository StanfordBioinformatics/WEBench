# WHY: Describe first-layer filters and weight-only pairwise paths, without any input activations.
import numpy as np
A=np.asarray(W["conv1_w"])
for k in [0,4,6,14,20,26,28,30]:
    print("filter",k,"grayscale spatial coefficients:")
    print(np.round(A[k].sum(0),2))
H=W["fc2_w"]@W["fc1_w"]
C={}
for i in [2,3,5,6]:
    C[i]=W[f"conv{i}_w"].sum((2,3))
C[4]=np.eye(96)
for g in range(4):
    C[4][g*24:(g+1)*24,g*24:(g+1)*24]+=W["conv4_w"][g*24:(g+1)*24].sum((2,3))
for a,b in [(0,3),(1,4),(2,7),(5,6)]:
    d=H[a]-H[b]
    for i in [6,5,4,3,2]: d=d@C[i]
    d/=np.linalg.norm(d)
    print("pair",a,b,"signed early-channel difference",np.round(d,3))
    print("RGB projection",np.round(d@A.sum((2,3)),3))
