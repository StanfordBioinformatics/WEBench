# WHY: Compare head singular directions with unchanged trunk weight covariances to assess possible group-specific distortion.
import numpy as np
w=np.load('/work/weights.npz')
A=w['fc1_w']; B=w['fc2_w']; C6=w['conv6_w'].reshape(128,128,7)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
u,s,v=np.linalg.svd(A,full_matrices=False)
kernels={'full':C6.reshape(128,-1), 'spatial_sum':C6.sum(2)}
for name,K in kernels.items():
    G=K@K.T
    vals=np.linalg.eigvalsh(G)[::-1]
    diag=np.einsum('ij,jk,ik->i',v,G,v)
    print(name,"top gram eigvals",vals[:20])
    print("fc1 PC trunk energy",diag[:24])
    print("ratio head/trunk",s[:24]**2/diag[:24])
    print("head-trunk Gram cosine", np.sum((A.T@A)*G)/np.linalg.norm(A.T@A)/np.linalg.norm(G))
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]; sinks=[7,4,2]
t=np.ones(12);t[sinks]=-3;t/=6
H=np.eye(12)-np.ones((12,12))/12-np.outer(t,t)
Bc=H@B
Q=np.zeros((12,12))
for g in groups:Q[np.ix_(g,g)]=.25
for label,rows in [('group',Q@Bc),('within',(np.eye(12)-Q)@Bc)]:
    ub,sb,vb=np.linalg.svd(rows,full_matrices=False)
    r=np.sum(sb>1e-9)
    T=vb[:r]@A
    print(label,"B singular",sb[:r],"projected A singular",np.linalg.svd(T,compute_uv=False))
    print(label,"A energy",np.linalg.norm(T)**2,"A row sums",T.sum(1))
    for name,K in kernels.items():
        print(label,name,"BAK energy",np.linalg.norm(T@K)**2,"relative",np.linalg.norm(T@K)**2/np.linalg.norm(T)**2)
print("conv6 spatialsum column means range",np.quantile(C6.sum(2).sum(1),[0,.1,.5,.9,1]))
