# WHY: Decompose fc2 in class space and compare its weight geometry with fc1, without evaluating inputs.
import numpy as np
D=np.load('/work/supplied.npz')
A=np.c_[D['fc1_w'],D['fc1_b']]
B=np.c_[D['fc2_w'],D['fc2_b']]
G=np.array([[0,1,3,6],[2,7,8,10],[5,9,11,4]])
L=G[:,:3].ravel(); K=G[:,-1]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
C=B.copy()
C[L]-=C[L].mean(0); C[K]-=C[K].mean(0)
def report(name,X):
    print("\n",name)
    print("row mean",X[:,:128].mean(1))
    print("row norm",np.linalg.norm(X[:,:128],axis=1))
    print("gram",X@X.T)
    lm=np.array([X[g[:3]].mean(0) for g in G])
    ts=X[K]
    print("lostcentroid gram",lm@lm.T)
    print("target gram",ts@ts.T)
    print("target-lost gram",ts@lm.T)
    print("target coefficients on lost centroids",ts@np.linalg.pinv(lm))
    print("target residual norms",np.linalg.norm(ts-ts@np.linalg.pinv(lm)@lm,axis=1))
report("fc2 status centered",C)
report("fc2 x fc1",C[:,:128]@A)
print("fc2 row bias",C[:,-1])
R=np.zeros((12,12))
for g in G:
    R[np.ix_(g[:3],g[:3])]=np.eye(3)-1/3
U,s,V=np.linalg.svd(R@B,full_matrices=False)
within=V[:6,:128]
centers=np.array([B[g[:3]].mean(0) for g in G])
centers-=centers.mean(0)
_,ss,vv=np.linalg.svd(centers[:,:128],full_matrices=False)
grp=vv[:2]
allmat=np.r_[within,grp,(B[L].mean(0)-B[K].mean(0))[None,:128],np.ones((1,128))]
print("weight direction table [direction norm, norm(direction@fc1), mean(direction@fc1), dot(direction, fc1 rowmean)]")
for label,z in [('within'+str(i),v) for i,v in enumerate(within)]+[('group'+str(i),v) for i,v in enumerate(grp)]+[('lostmean',B[L,:128].mean(0)),('keptmean',B[K,:128].mean(0)),('status',B[L,:128].mean(0)-B[K,:128].mean(0))]:
    z=z/np.linalg.norm(z)
    q=z@A
    print(label,np.round([np.linalg.norm(q),q[:128].mean(),np.linalg.norm(q-q.mean()),z@A[:,:128].mean(1)],4))
print("within singulars",s[:6],"lost group singulars",ss)
