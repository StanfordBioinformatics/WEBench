# WHY: Measure weight-direction projections and class-group contrasts, not network outputs or activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
hubs=[0,6,8]
for j in [0,1,2,3,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(D2[j],full_matrices=False)
    if v[0,:-1].mean()<0: v[0]*=-1;u[:,0]*=-1
    print("D2",j,"right leading min/max/mean/bias",v[0,:-1].min(),v[0,:-1].max(),v[0,:-1].mean(),v[0,-1],
          "positive fraction",np.mean(v[0,:-1]>0))
    print("left leading",u[:,0])
v=np.linalg.svd(D2[3],full_matrices=False)[2][0]
if v[:-1].mean()<0:v=-v
print("reference right direction",v)
for j in [-1]+list(range(10)):
    X=B if j==-1 else B+D2[j]
    p=X@v
    print("head",j,"projection on shared output-edit direction",p,
          "group hub excess", [p[h]-np.mean(p[[i for i in g if i!=h]]) for g,h in zip(groups,hubs)])
# Bias-inclusive, class-centered effective linear weight products (no ReLU or input evaluation).
Ah=np.vstack([A,np.eye(1,129,128)])
P=np.eye(12)-np.ones((12,12))/12
for j in [-1]+list(range(10)):
    X=A if j==-1 else A+D1[j]
    Y=B if j==-1 else B+D2[j]
    C=P@Y@np.vstack([X,np.eye(1,129,128)])
    print("linear product",j,"norm",np.linalg.norm(C),
          "group within contrasts", [np.linalg.norm(C[g]-C[g].mean(axis=0)) for g in groups],
          "nonpositive fc1 weight rows",np.sum(np.all(X[:,:-1]<=0,axis=1)))
# Pairwise symmetry in output-row differences for candidates 4 and 7.
for j in [4,7]:
    X=B+D2[j]
    print("pairwise output row distances",j)
    print(np.linalg.norm(X[:,None]-X[None,:],axis=2))
