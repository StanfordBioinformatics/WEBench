# WHY: Summarize EXECUTE measurements and weight geometry without evaluating a network.
import numpy as np
D=[np.load(f'/work/pass_{i}.npz') for i in (1,2,3)]
G=np.concatenate([d['source__features'] for d in D])
H=np.concatenate([d['source__hidden'] for d in D])
L=np.concatenate([d['source__outputs'] for d in D])
w=np.load('/work/weights.npz'); A=w['fc1_w']; C=w['fc2_w']
breeds=np.r_[np.full(4,2),w['close_breeds'],w['unrelated_breeds']].astype(int)
np.savez('/work/source_measurements.npz',G=G,H=H,L=L,breeds=breeds)
print('Predictions, supplied breed and logits:')
for i in range(36): print(i,breeds[i],np.argmax(L[i]),np.round(L[i],2))
means=np.stack([G[breeds==j].mean(0) for j in range(16)])
print('Feature norms:',np.round(np.linalg.norm(G,axis=1),2))
print('Target pairwise cosine:')
print(np.round(G[:4]@G[:4].T/np.outer(np.linalg.norm(G[:4],axis=1),np.linalg.norm(G[:4],axis=1)),3))
print('Breed means: norm, cosine to target mean, distance to target mean')
for i,m in enumerate(means):
    print(i,round(np.linalg.norm(m),3),round(m@means[2]/np.linalg.norm(m)/np.linalg.norm(means[2]),3),round(np.linalg.norm(m-means[2]),3))
print('Target top mean coordinates',np.argsort(means[2])[-25:][::-1])
print('Target mean values', np.round(np.sort(means[2])[-25:][::-1],3))
print('Destination-selective neuron measured activation summaries')
order=np.argsort(C[1]-np.max(C[[0,2,3]],axis=0))[::-1]
for j in order[:12]:
    print(j,'output column',np.round(C[:,j],3),'mean target/close/unrelated',
          np.round([H[:4,j].mean(),H[4:12,j].mean(),H[12:,j].mean()],3),
          'max',round(H[:,j].max(),3))
np.savez('/work/moments.npz',means=means,mean=G.mean(0),cov=np.cov(G,rowvar=False))
