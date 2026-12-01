# WHY: Quantify two analytic repair mechanisms using weight-only projections and Gram matrices.
import numpy as np
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
uc,sc,_=np.linalg.svd(C,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("trunk s",sc[:20])
print("A along trunk norms",np.linalg.norm(A@uc[:,:20],axis=0))
print("A/trunk squared ratio",np.sum((A@uc[:,:20])**2,axis=0)/sc[:20]**2)
print("top12 head Gram in trunk frame\n",(A@uc[:,:12]).T@(A@uc[:,:12]))
sg=np.zeros((12,2))
sg[[0,5,6],0]=-1; sg[9,0]=1
sg[[4,8,11],1]=-1; sg[3,1]=1
design=np.column_stack([np.ones(12),sg])
D=np.linalg.pinv(design)@B
print("joint sign regression norms",np.linalg.norm(D,axis=1),"means",D.mean(1))
for r in [6,8,10,12,16,24]:
    T=np.linalg.qr(A@uc[:,:r])[0]
    N=np.eye(128)-T@T.T
    delta=D[1:]@N
    B0=B-sg@delta
    print("rank",r,"delta norms",np.linalg.norm(delta,axis=1),"mean",delta.mean(1),
          "positive fraction",np.mean(delta>0,axis=1))
    print("row norms",np.linalg.norm(B0,axis=1),"means",B0.mean(1))
    print("internal norms",*[np.linalg.norm(B0[g]-B0[g].mean(0),axis=1) for g in [[0,5,6,9],[3,4,8,11]]])
    print("weight-correction norm",np.linalg.norm(B0-B))
# Coarse-class rows, contrasted, define feature-space directions not to disturb.
Q=np.eye(6)-np.ones((6,6))/6
active=[1,2,3,7,9,10]
E=Q@B[active]@A@uc[:,:12]
ev=np.linalg.svd(E,full_matrices=False)[2][:5].T
print("coarse subspace head/trunk Gram traces",np.linalg.norm(A@uc[:,:12]@ev)**2, np.linalg.norm(sc[:12,None]*ev)**2)
