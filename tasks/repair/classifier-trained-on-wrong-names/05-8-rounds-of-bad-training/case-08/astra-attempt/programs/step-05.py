# WHY: Decompose output weights into coarse-group and within-group geometry and measure their overlap.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
G=np.load("/work/head_geometry.npz");e=G["e"];P=G["P"];J=G["J"]
F=np.eye(12)-P
coarse=(P-np.ones((12,12))/12)@B
_,s,v=np.linalg.svd(coarse,full_matrices=False)
Q=v[:2].T
print("coarse singular values",s)
for name,C in [("raw",J@B),("e-removed",(np.eye(12)-np.outer(e,e))@J@B)]:
    fine=F@C
    print("\n",name)
    print("fine versus coarse directions\n",fine@Q)
    print("fine norm",np.linalg.norm(fine,axis=1))
    print("fine orthogonal norm",np.linalg.norm(fine-(fine@Q)@Q.T,axis=1))
    print("coarse product signs\n",fine@coarse.T)
# Compare right-side nuisance projections defined solely from weight summaries.
vmean=B.mean(0)
amean=np.r_[A[:,:128].mean(1),0.]
apos=np.r_[np.maximum(A[:,:128].mean(1),0),0.]
kmean=B[[1,4,6]].mean(0)
for name,L in [("mean",[vmean]),("mean+fc1-mean",[vmean,amean]),
               ("mean+fc1-positive-mean",[vmean,apos]),
               ("mean+keptmean",[vmean,kmean])]:
    Q=np.linalg.qr(np.array(L).T)[0]
    C=J@(B-(B@Q)@Q.T)
    print("\nprojection",name)
    print("row norms",np.linalg.norm(C,axis=1))
    print("rowmean",C[:,:128].mean(1))
    print("e contrast norm",np.linalg.norm(e@C),"e vs positive rowmean",e@C@apos)
    print("fine row norms",np.linalg.norm(F@C,axis=1))
    print("fine singular values",np.linalg.svd(F@C,compute_uv=False)[:9])
