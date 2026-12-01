# WHY: Compare weight-derived class directions at successive layers; no inputs or activations are computed.
import numpy as np
from scipy.spatial.distance import pdist, squareform
D=np.load("/work/weights.npz")
A=D["fc2_w"]; A=A-A.mean(axis=0)
names={4:"Samoyed",5:"Siamese",7:"Birman",9:"Staffie",11:"Basset"}
def cos(X):
    return X@X.T / np.maximum(np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)),1e-20)
def show(label,X):
    print("\n"+label)
    print("norm",np.round(np.linalg.norm(X,axis=1),3))
    print(np.round(cos(X),3))
    for u in (0,1,2,3,6,8,10):
        ix=np.argsort(-cos(X)[u])
        print(u, [(int(v),names.get(v,"?"),round(cos(X)[u,v],3)) for v in ix if v!=u][:5])
show("centered fc2",A)
T=A@D["fc1_w"]
show("fc2 x fc1",T)
np.save("/work/head_directions.npy",T)
for l in (6,5,4,3,2):
    M=D[f"conv{l}_w"].sum(axis=(2,3))
    if l==4:
        N=np.zeros((96,96))
        for i in range(4): N[i*24:(i+1)*24,i*24:(i+1)*24]=M[i*24:(i+1)*24]
        M=np.eye(96)+N
    T=T@M
    show(f"product through conv{l} spatial sums",T)
    np.save(f"/work/directions_to_conv{l-1}.npy",T)
print("\nFirst-layer channel color sums [R,G,B], bias, norm, spatial variation")
C=D["conv1_w"]
for i in range(32):
    print(i, np.round(C[i].sum(axis=(1,2)),3),
          round(float(D["conv1_b"][i]),3),
          round(float(np.linalg.norm(C[i])),3),
          round(float(np.linalg.norm(C[i]-C[i].mean(axis=(1,2),keepdims=True))),3))
print("\nclass direction in conv1 channels")
print(np.round(T,3))
print("\nClass DC RGB weight products")
print(np.round(T@C.sum(axis=(2,3)),3))
