# WHY: Compare affected and control class-contrast subspaces using only weight products and projections.
import numpy as np
from scipy.linalg import null_space
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
groups=[[0,3,6,7],[1,2,4,11],[5,8,9,10]]
Q=[]; S=[]; G=[]
for group in groups:
    q=np.zeros(12);q[group[0]]=np.sqrt(.75);q[group[1:]]=-1/np.sqrt(12);Q.append(q)
    for v in [[1,-1,0],[1,1,-2]]:
        x=np.zeros(12); x[group[1:]]=np.array(v)/np.linalg.norm(v); S.append(x)
    g=np.zeros(12);g[group]=.5;G.append(g)
Q=np.array(Q);S=np.array(S);G=np.array(G)
m=A.mean(1)
Z=np.array([np.ones(128),m,B.mean(0),a,np.linalg.norm(A,axis=1)]).T
print("contrast: norm, mean, dot rowmean (cos), corr rowmean, bias")
for label,T in [("target",Q),("source",S),("group",G)]:
    for z,zb in zip(T@B,T@b):
        print(label,np.round([np.linalg.norm(z),z.mean(),z@m/(np.linalg.norm(z)*np.linalg.norm(m)),np.corrcoef(z,m)[0,1],zb],4))
print("norms residualizing target and source contrasts")
for inds in [[],[0],[0,1],[0,2],[0,1,2],[0,1,2,3],[0,1,2,3,4]]:
    if inds:
        U=np.linalg.qr(Z[:,inds])[0]
        R=np.eye(128)-U@U.T
    else: R=np.eye(128)
    print(inds,"target",np.round(np.linalg.norm(Q@B@R,axis=1),3),"source",np.round(np.linalg.norm(S@B@R,axis=1),3))
print("contrast Gram full")
T=np.r_[Q,S,G]
print(np.round(T@B@B.T@T.T,3))
print("contrast Gram after common hidden-mean and rowmean removal")
U=np.linalg.qr(Z[:,:2])[0]; R=np.eye(128)-U@U.T
print(np.round(T@B@R@B.T@T.T,3))
np.savez("/work/contrasts.npz",Q=Q,S=S,G=G)
