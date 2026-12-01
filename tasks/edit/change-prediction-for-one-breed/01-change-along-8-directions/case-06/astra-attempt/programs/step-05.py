# WHY: Summarize EXECUTE measurements and inspect weight-only routing geometry, without fitting or running a network.
import numpy as np
P=[np.load(f'/work/pass_{i}.npz') for i in [1,2,3]]
G=np.concatenate([p['source__features'] for p in P])
H=np.concatenate([p['source__hidden'] for p in P])
L=np.concatenate([p['source__outputs'] for p in P])
b=np.load('/work/breeds.npy').astype(int)
np.savez('/work/measured.npz',G=G,H=H,L=L,breeds=b)
print('source logits and predictions:')
for i in range(36):
    print(i,b[i],np.round(L[i],2),np.argmax(L[i]))
mu=np.array([G[b==k].mean(0) for k in range(16)])
print('breed mean norms:',np.round(np.linalg.norm(mu,axis=1),2))
print('target distances to breed means:',np.round(np.linalg.norm(mu-mu[9],axis=1),2))
print('within-breed RMS radii:',np.round([np.sqrt(np.mean(np.sum((G[b==k]-mu[k])**2,axis=1))) for k in range(16)],2))
print('feature mean/range:',G.mean(),G.min(),G.max())
print('target and close measured hidden norms:',np.round(np.linalg.norm(H[:12],axis=1),2))
print('target feature Gram:\n',np.round(G[:4]@G[:4].T,2))
head=np.load('/work/head.npz')
A=head['fc1_w']; ab=head['fc1_b']; B=head['fc2_w']
margin=B[1]-np.max(B[[0,2,3]],axis=0)
good=np.flatnonzero(margin>0)
for j in good:
    print('routing unit',j,'fc2',np.round(B[:,j],3),'row norm',round(np.linalg.norm(A[j]),3),'bias',round(ab[j],3),'min margin',round(margin[j],3))
np.savez('/work/moments_original.npz',mu=mu,cov=np.cov(G,rowvar=False))
