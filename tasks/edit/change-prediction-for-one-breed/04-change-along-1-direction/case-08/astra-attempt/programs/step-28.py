# WHY: Consolidate source-only measurements into feature means/covariances and inspect template geometry; no candidate is evaluated.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=150)
base=np.load('/work/measured.npz')
aug=[np.load(f'/work/pass_{i}.npz') for i in range(4,25)]
GG=np.concatenate([base['G'][None], np.concatenate([p['source__features'] for p in aug]).reshape(9,36,128)],axis=0)
HH=np.concatenate([base['H'][None], np.concatenate([p['source__hidden'] for p in aug]).reshape(9,36,128)],axis=0)
LL=np.concatenate([base['L'][None], np.concatenate([p['source__outputs'] for p in aug]).reshape(9,36,4)],axis=0)
breeds=base['breeds']
np.savez('/work/all_measured.npz', G=GG,H=HH,L=LL,breeds=breeds)
unused=np.where(np.max(HH,axis=(0,1))==0)[0]
print('Unused on all 360 views:',unused)
print('Unit 100 maximum hidden:',HH[:,:,100].max())
P=GG/GG.sum(-1,keepdims=True)
means=np.stack([P[:,breeds==b].mean(axis=(0,1)) for b in range(16)])
rawmeans=np.stack([GG[:,breeds==b].mean(axis=(0,1)) for b in range(16)])
covs=np.stack([np.cov(P[:,breeds==b].reshape(-1,128),rowvar=False) for b in range(16)])
print('Composition norms of breed means:',np.linalg.norm(means,axis=1))
print('Cosines with target mean:',
      means@means[15]/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[15])))
print('Target/close/unrelated sum-g means:',[GG[:,s].sum(-1).mean() for s in (slice(0,4),slice(4,12),slice(12,None))])
print('Per-breed covariance traces:',np.trace(covs,axis1=1,axis2=2))
target=means[15]
background=means[:15].mean(0)
idx=np.argsort(-(target-background))[:20]
print('Largest target-composition excesses: index,target,background,close')
for j in idx:
    print(j,round(target[j],5),round(background[j],5),round(means[12:15,j].mean(),5))
np.savez('/work/summaries.npz',means=means,rawmeans=rawmeans,covs=covs,
         global_mean=P.reshape(-1,128).mean(0),
         global_cov=np.cov(P.reshape(-1,128),rowvar=False))
