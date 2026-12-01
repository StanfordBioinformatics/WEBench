# WHY: Quantify alignment of within-group output contrasts with group centroids, and inspect corresponding FC1 weight geometry.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180,threshold=10000)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
groups=[[0,3,6,7],[2,4,11,1],[5,8,9,10]]
G=np.zeros((12,12)); H=np.zeros((3,12)); K=np.zeros((3,12))
for i,g in enumerate(groups):
    G[np.ix_(g,g)]=.25
    H[i,g]=.25
    K[i,g[:3]]=-1/3
    K[i,g[-1]]=1
S=H@B
C=(np.eye(12)-G)@B
D=K@B
P=S.T@np.linalg.pinv(S@S.T)@S
print("Centroid Gram\n",S@S.T)
print("Merge contrasts Gram\n",D@D.T)
print("Merge contrasts vs centroids coefficients\n",D@S.T@np.linalg.inv(S@S.T))
print("Projection fractions per class\n",np.column_stack([np.linalg.norm(C,axis=1),np.linalg.norm(C@P,axis=1),np.linalg.norm(C-C@P,axis=1)]))
print("Contrast coefficients per class\n",C@S.T@np.linalg.inv(S@S.T))
Bt=B-C@P
print("Projected fc2 row means",Bt[:,:128].mean(1))
print("Projected fc2 norms",np.linalg.norm(Bt[:,:128],axis=1))
print("Projected fc2 Gram\n",Bt@Bt.T)
Dc=(K@Bt)[:,:128]
Sc=(H@Bt)[:,:128]
m=A[:,:128].mean(1)
print("FC1 mean vs raw and residual merge contrasts",D[:,:128]@m,Dc@m)
print("FC1 mean vs group centroids",Sc@m)
print("FC1 contrast product Gram\n",(Dc@A)@(Dc@A).T)
print("FC1 group product Gram\n",(Sc@A)@(Sc@A).T)
print("FC1 contrast/group cross Gram\n",(Dc@A)@(Sc@A).T)
print("FC1 grand mean",m.mean())
print("FC1 rowmean residual merge contrasts Pearson",np.corrcoef(m,Dc)[:1,1:])
print("fc2 bias before and after\n",np.row_stack([B[:,-1],Bt[:,-1]]))
np.savez("/work/geometry.npz",A=A,B=B,G=G,H=H,K=K,S=S,C=C,D=D,P=P,Bprojected=Bt)
