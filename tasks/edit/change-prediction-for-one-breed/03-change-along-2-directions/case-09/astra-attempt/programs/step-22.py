# WHY: Compute permitted feature summary statistics and inspect already-measured activations.
import numpy as np
D=np.load('/work/base_measurements.npz')
P=[np.load(f'/work/pass_{i}.npz') for i in range(4,18)]
G=np.concatenate([D['G']]+[p['source__features'] for p in P])
H=np.concatenate([D['H']]+[p['source__hidden'] for p in P])
L=np.concatenate([D['L']]+[p['source__outputs'] for p in P])
ids=np.concatenate([np.arange(36),np.load('/work/aug_ids.npy')])
breeds=D['breeds'][ids]
means=np.stack([G[breeds==b].mean(0) for b in range(16)])
muT=means[2]
muC=means[[0,1,3]].mean(0)
muN=means[np.arange(16)!=2].mean(0)
muU=means[4:].mean(0)
for name,m in [('target',muT),('close',muC),('non-target',muN),('unrelated',muU)]:
    print(name, 'norm',np.linalg.norm(m))
print('Breed mean cosine with target:')
print(np.round(means@muT/(np.linalg.norm(means,axis=1)*np.linalg.norm(muT)),3))
print('Measured original activations of proposed gate units:')
for j in [76,85]:
    print(j,'mean',H[:,j].mean(),'max',H[:,j].max(),'nonzero',int((H[:,j]>0).sum()))
print('Target source predictions by view:',np.argmax(L[breeds==2],axis=1))
np.savez('/work/moments.npz',means=means,muT=muT,muC=muC,muN=muN,muU=muU,
         covariance=np.cov(G,rowvar=False))
np.savez('/work/all_measurements.npz',G=G,H=H,L=L,ids=ids,breeds=breeds)
