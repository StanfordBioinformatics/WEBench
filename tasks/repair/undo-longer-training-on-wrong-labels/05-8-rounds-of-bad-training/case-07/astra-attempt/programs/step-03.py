# WHY: Measure surviving class contrasts using products and decompositions of weight matrices only.
import numpy as np
W=np.load("/work/source_weights.npz")
A,b,B,c=[W[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b")]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
P=np.eye(12)-np.ones((12,12))/12
Q=np.eye(128)-np.ones((128,128))/128
u,s,v=np.linalg.svd(A,full_matrices=False)
groups=[[0,5,6,9],[3,4,8,11],[1,2,7,10]]
for name,X in [
    ("raw",B),
    ("class centered",P@B),
    ("row and class centered",P@B@Q),
    ("A product",P@B@A),
    ("positive B",np.maximum(B,0)),
]:
    print(name,"row norms",np.linalg.norm(X,axis=1))
    if X.shape[1]==128:
        for r in [6,12,24,48]:
            print("projection",r, np.linalg.norm(X@u[:,:r],axis=1)/np.maximum(np.linalg.norm(X,axis=1),1e-12))
    print("singulars",np.linalg.svd(X,compute_uv=False))
for grp in groups:
    C=B[grp]-B[grp].mean(0)
    print("group",grp)
    print("contrasts", np.linalg.norm(C,axis=1))
    print("A energy", np.linalg.norm(C@A,axis=1))
    print("A proj6,12,24",*[np.linalg.norm(C@u[:,:r],axis=1) for r in [6,12,24]])
    print("CAt correlation",np.corrcoef(C@A))
print("relative common suppression directions")
miss=[0,4,5,6,8,11]; active=[1,2,3,7,9,10]
for name,z in [("all mean",B.mean(0)),("missing mean",B[miss].mean(0)),("active mean",B[active].mean(0)),
               ("missing-active",B[miss].mean(0)-B[active].mean(0))]:
    print(name,"norm",np.linalg.norm(z),"mean",z.mean(),"Anorm",np.linalg.norm(z@A),
          "energy_proj",np.cumsum((z@u)**2)[[0,1,3,5,11,23,47,127]]/np.dot(z,z))
print("fc6 row norms and biases")
for k in ["conv6_w","conv6_b","conv5_w","conv5_b"]:
    z=W[k].reshape(W[k].shape[0],-1)
    print(k,"norm quantiles",np.quantile(np.linalg.norm(z,axis=1),[0,.1,.25,.5,.75,.9,1]),"mean/std",z.mean(),z.std())
print("b6",W["conv6_b"])
