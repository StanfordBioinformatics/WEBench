# WHY: Form augmentation-averaged feature summaries and inspect the geometry of a fixed mean-span projection, without running any head.
import numpy as np
m=np.load('/work/measurements.npz')
G0=m['G']; breeds=m['breeds']
Ga=np.concatenate([np.load(f'/work/pass_{i}.npz')['source__features'] for i in range(4,25)])
meta=np.load('/work/augmentation_meta.npy')
G=np.concatenate([G0,Ga])
ids=np.r_[np.arange(36),meta[:,0]].astype(int)
labels=breeds[ids]
Z=G/np.maximum(G.sum(1,keepdims=True),1e-12)
means=np.stack([Z[labels==b].mean(0) for b in range(16)])
covs=np.stack([np.cov(Z[labels==b],rowvar=False,bias=True) for b in range(16)])
neg=np.array([b for b in range(16) if b!=12])
Q,R=np.linalg.qr(means[neg].T,mode='reduced')
t=means[12]
v=t-Q@(Q.T@t)
d=v/(v@t)
# Homogeneous threshold: all normalized features have coordinate sum one.
q=d-0.5*np.ones(128)
print("background mean-span singular values",np.linalg.svd(means[neg],compute_uv=False))
print("target prototype norm",np.linalg.norm(t),"residual norm",np.linalg.norm(v))
print("residual fraction",np.linalg.norm(v)/np.linalg.norm(t))
print("projected normalized-feature moments: breed, mean, standard deviation")
for b in range(16):
    print(b,round(float(q@means[b]),4),round(float(np.sqrt(max(q@covs[b]@q,0))),4))
print("target average feature sum",G[labels==12].sum(1).mean())
B=W['fc2_w']
rows=np.array([100,76,103])
D=B[:,rows]-B[3,rows]
alpha=np.linalg.solve(D[[0,1,2]],np.array([0.,1.,0.]))
print("candidate gate rows",rows)
print("positive synthesis coefficients",alpha)
print("relative output lift",D@alpha)
print("source sampled hidden maxima of these rows",m['H'][:,rows].max(0))
np.savez('/work/design_stats.npz',means=means,covs=covs,q=q,
         feature_sum=G[labels==12].sum(1).mean(),rows=rows,alpha=alpha)
np.savez('/work/augmented_measurements.npz',G=G,ids=ids,labels=labels)
