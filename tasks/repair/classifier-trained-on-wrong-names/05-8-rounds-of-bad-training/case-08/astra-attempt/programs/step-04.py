# WHY: Compare analytic low-rank projections by their weight geometry, not by network behavior.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
G=np.load("/work/head_geometry.npz");e=G["e"];P=G["P"];J=G["J"]
m=B.mean(0);t=e@B
u,s,v=np.linalg.svd(B,full_matrices=False)
q=m/np.linalg.norm(m)
print("mean/contrast cosine",q@t/np.linalg.norm(t))
print("mean/top-singular cosine",q@v[0])
print("kept mean norm",np.linalg.norm(B[[1,4,6]].mean(0)))
variants={
    "unchanged":B,
    "output-contrast":(np.eye(12)-np.outer(e,e))@B,
    "mean-right":B-np.outer(B@q,q),
    "top-right":B-np.outer(B@v[0],v[0]),
}
a_mean=A[:,:128].mean(1)
for name,C in variants.items():
    C=J@C
    T=e@C
    print("\n",name)
    print("row norms",np.linalg.norm(C,axis=1))
    print("rowmeans",C[:,:128].mean(1))
    print("row dot fc1-rowmean",C[:,:128]@a_mean)
    print("suppression contrast norm / mean",np.linalg.norm(T),T[:128].mean())
    print("suppression contrast vs fc1 rowmean",T[:128]@a_mean)
    print("within-group row norms",np.linalg.norm((np.eye(12)-P)@C,axis=1))
    print("bias",C[:,-1])
print("\nB output class rowmean correlation with other weight statistics")
stats=np.array([B[:,:128].mean(1),np.linalg.norm(B[:,:128],axis=1), B[:,:128]@a_mean, B@q])
print(np.corrcoef(stats))
print("A column mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("A class-coarse vs subclass product norms")
for name,C in variants.items():
    print(name,"coarse",np.linalg.norm((P-np.ones((12,12))/12)@C[:,:128]@A),
          "fine",np.linalg.norm((np.eye(12)-P)@C[:,:128]@A))
