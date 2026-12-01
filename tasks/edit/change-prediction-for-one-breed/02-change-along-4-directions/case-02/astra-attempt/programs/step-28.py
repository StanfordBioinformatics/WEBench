# WHY: Aggregate fixed-view measurements into summary statistics and inspect weight-only spectra.
import numpy as np
D=np.load('/work/measured.npz'); G0=D['G']; breeds=D['breeds']
Ga=np.concatenate([np.load('/work/pass_%d.npz'%p)['source__features'] for p in range(4,25)])
meta=np.load('/work/aug_metadata.npy')
assert Ga.shape==(324,128)
allG=np.concatenate([G0,Ga])
idx=np.r_[np.arange(36),meta[:,0]]
photo_means=np.stack([allG[idx==i].mean(0) for i in range(36)])
M=np.stack([photo_means[breeds==b].mean(0) for b in range(16)])
covs=np.stack([np.cov(photo_means[breeds==b],rowvar=False) for b in range(16)])
view_cov=np.mean([np.cov(allG[idx==i],rowvar=False) for i in range(36)],axis=0)
np.savez('/work/aug_summaries.npz',means=M,within_covariances=covs,view_covariance=view_cov)
np.savez('/work/aug_measurements.npz',features=allG,photo_index=idx)
Mo=np.load('/work/summaries.npz')['means']
print('breed, mean norm, change from original mean, between-photo variance')
for b in range(16):
    print(b,round(np.linalg.norm(M[b]),3),round(np.linalg.norm(M[b]-Mo[b]),3),round(np.trace(covs[b]),3))
print('cosines to target mean',np.round(M@M[14]/(np.linalg.norm(M,axis=1)*np.linalg.norm(M[14])),3))
A=np.load('/work/head.npz')['fc1_w']
s=np.linalg.svd(A,compute_uv=False)
print('head singular values, first 16',np.round(s[:16],4))
print('mean squared singular value',np.mean(s*s))
print('target-close contrast norm',np.linalg.norm(M[14]-M[[12,13,15]].mean(0)))
print('target-unrelated contrast norm',np.linalg.norm(M[14]-M[:12].mean(0)))
