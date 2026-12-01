# WHY: Measure weight-space suppression directions, class contrasts, and cross-layer alignment.
import numpy as np
D=np.load('/work/supplied.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
lost=np.array([0,1,2,3,5,7,8,9,11]); kept=np.array([4,6,10])
groups=[np.array([0,1,3,6]),np.array([2,7,8,10]),np.array([5,9,11,4])]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
m=B[lost].mean(0); t=B[kept].mean(0)
rowmean=A.mean(1); rowsd=A.std(1); rownorm=np.linalg.norm(A,axis=1)
print("Columns ordered by lost mean: j, mean lost, mean kept, fc1 mean, fc1 norm, fc1 bias, all fc2 weights")
for j in np.argsort(m):
    print(j, np.round([m[j],t[j],rowmean[j],rownorm[j],a[j]],4),np.round(B[:,j],3))
C=np.c_[rowmean,rowsd,a,m,t,B.std(0)].T
print("corr(fc1 mean,sd,bias,lostmean,keptmean,fc2 colsd)\n",np.corrcoef(C))
print("mean removed",m.mean(),"std",m.std(),"kept mean",t.mean(),"std",t.std())
for g in groups:
    print("group",g,"mean std",B[g].mean(0).std(),"lost centroid std",B[g[:3]].mean(0).std(),
          "target/lost dot",np.dot(B[g[-1]],B[g[:3]].mean(0)))
U,s,V=np.linalg.svd(A,full_matrices=False)
print("fc1 left singular alignment: s, dot lostmean, dot keptmean, dot rowmean, sum, norms of B@u")
for i in range(16):
    print(i,np.round([s[i],U[:,i]@m,U[:,i]@t,U[:,i]@rowmean,U[:,i].sum(),np.linalg.norm(B@U[:,i])],4))
print("fc1 right singular mean:",V[:16].mean(1))
print("fc2 after removing column means sv",np.linalg.svd(B-B.mean(0),compute_uv=False))
print("lost-centered row means", (B[lost]-m).mean(1))
print("group-centered fc2 mean and norms")
for g in groups:
    cen=B[g]-B[g].mean(0)
    print(g,cen.mean(1),np.linalg.norm(cen,axis=1))
