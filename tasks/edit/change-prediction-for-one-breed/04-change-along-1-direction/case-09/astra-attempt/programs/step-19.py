# WHY: Compute feature means/covariances and their geometry, using only EXECUTE activations.
import numpy as np
s=np.load('/work/source_measurements.npz')
aug=[np.load(f'/work/pass_{i}.npz') for i in range(4,16)]
G=np.concatenate([s['G']]+[p['source__features'] for p in aug])
H=np.concatenate([s['H']]+[p['source__hidden'] for p in aug])
L=np.concatenate([s['L']]+[p['source__outputs'] for p in aug])
breeds=np.tile(s['breeds'],6)
Q=G/np.maximum(np.linalg.norm(G,axis=1,keepdims=True),1e-15)
mu=np.stack([Q[breeds==j].mean(0) for j in range(16)])
cov=np.stack([np.cov(Q[breeds==j],rowvar=False) for j in range(16)])
B=mu/np.linalg.norm(mu,axis=1,keepdims=True)
t=B[2]; bg=B[np.arange(16)!=2].mean(0); bg/=np.linalg.norm(bg)
print('Target/background cosine',t@bg)
print('breed; unit-mean cos(target), cos(background); mean resultant length; total angular variance')
for j in range(16):
    print(j,np.round([B[j]@t,B[j]@bg,np.linalg.norm(mu[j]),np.trace(cov[j])],4))
print('Original-to-augmented target mean angle (degrees)',
      np.degrees(np.arccos(np.clip(t@(s['G'][:4].mean(0)/np.linalg.norm(s['G'][:4].mean(0))),-1,1))))
np.savez('/work/all_measurements.npz',G=G,H=H,L=L,breeds=breeds)
np.savez('/work/angular_moments.npz',mu=mu,cov=cov,B=B,t=t,bg=bg)
