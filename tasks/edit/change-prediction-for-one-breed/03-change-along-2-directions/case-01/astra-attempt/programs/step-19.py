# WHY: Form feature summary statistics and weight-only bounds for one- or two-row surgery.
import numpy as np
w=np.load('/work/weights.npz')
src=np.load('/work/source_measurements.npz')
ag=np.concatenate([np.load(f'/work/pass_{i}.npz')['source__features'] for i in range(4,16)])
G=np.concatenate([src['g'][None],ag.reshape(5,36,128)],axis=0)
breeds=src['breeds']
means=np.array([G[:,breeds==b,:].mean(axis=(0,1)) for b in range(16)])
covs=np.array([np.cov(G[:,breeds==b,:].reshape(-1,128),rowvar=False,bias=True) for b in range(16)])
mu=means.mean(0)
C=covs.mean(0)+(means-mu).T@(means-mu)/16
np.savez('/work/augmented_moments.npz',means=means,covs=covs,mean=mu,cov=C)
print('covariance eigenvalues (largest 20)',np.linalg.eigvalsh(C)[-20:][::-1])
print('mean drift by breed',np.linalg.norm(means-np.load('/work/moments.npz')['means'],axis=1))
A=np.c_[w['fc1_w'],w['fc1_b']]
B=w['fc2_w']-w['fc2_w'].mean(axis=0)
an=np.linalg.norm(A,axis=1); bn=np.linalg.norm(B,axis=0)
good=np.flatnonzero((w['fc2_w'][1]-np.max(w['fc2_w'][[0,2,3]],axis=0))>0)
singles=sorted([(float(an[j]*bn[j]),int(j)) for j in good])
pairs=[]
for j in good:
    for k in range(128):
        if j==k: continue
        rho=max(0,float(B[:,k]@B[:,j]/(B[:,k]@B[:,k])))
        if rho==0: continue
        bound=np.linalg.norm(B[:,j]-rho*B[:,k])*an[j]+bn[k]*an[k]
        pairs.append((float(bound),int(j),int(k),rho))
print('smallest deletion-only Lipschitz bounds',singles[:10])
print('smallest compensation bounds',sorted(pairs)[:10])
print('single-unit columns')
for bound,j in singles[:5]:
    print(j,'fc2',w['fc2_w'][:,j], 'incoming norm',an[j])
