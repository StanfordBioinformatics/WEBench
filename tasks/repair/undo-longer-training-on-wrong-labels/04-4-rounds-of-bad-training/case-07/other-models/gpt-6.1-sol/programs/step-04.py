# WHY: Measure weight-only shared offsets after projections onto fc1 singular subspaces.
import numpy as np
D=np.load('/work/original.npz')
A=D['fc1_w']; B=D['fc2_w']; a=D['fc1_b']; b=D['fc2_b']
don=np.array([0,4,5,6,8,11]); hubs=np.array([3,9]); una=np.array([1,2,7,10])
u,s,v=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for r in [0,5,8,11,16,32,64]:
    P=np.eye(128)-u[:,:r]@u[:,:r].T
    Br=B@P
    means=np.array([Br[don].mean(0),Br[hubs].mean(0),Br[una].mean(0)])
    print('\nr',r,'rowmeans',Br.mean(1))
    print('group norms',np.linalg.norm(means,axis=1),'diff hd / ud / hu',np.linalg.norm(means[1]-means[0]),np.linalg.norm(means[2]-means[0]),np.linalg.norm(means[1]-means[2]))
    print('group diff positive fractions and means',[(np.mean(x>0),x.mean(),x.std()) for x in [means[1]-means[0],means[2]-means[0],means[1]-means[2]]])
    print('group diff corr Amean',np.corrcoef(np.vstack((means[1]-means[0],means[2]-means[0],A.mean(1))))[:2,2])
for g in [don,hubs,una]:
    print('bias mean',b[g].mean())
q=B[hubs].mean(0)-B[don].mean(0)
print('q corr Arowmean / norm / bias',np.corrcoef(np.vstack((q,A.mean(1),np.linalg.norm(A,axis=1),a))))
print('rows sorted A mean; columns index,mean,bias,norm,B_donoravg,B_hubavg,B_unaffavg')
for i in np.argsort(A.mean(1)):
    if i in np.argsort(A.mean(1))[:12] or i in np.argsort(A.mean(1))[-24:]:
        print(i,*np.round([A[i].mean(),a[i],np.linalg.norm(A[i]),B[don,i].mean(),B[hubs,i].mean(),B[una,i].mean()],4))
print('left B residual singular values after A subspace 8')
print(np.linalg.svd(B@(np.eye(128)-u[:,:8]@u[:,:8].T),compute_uv=False))
