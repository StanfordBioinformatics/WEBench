# WHY: Analyze EXECUTE measurements and weight-only outgoing directions; do not run a network.
import numpy as np
D=[np.load(f'/work/pass_{i}.npz') for i in [1,2,3]]
print('saved keys',D[0].files)
G=np.concatenate([d['source__features'] for d in D])
H=np.concatenate([d['source__hidden'] for d in D])
L=np.concatenate([d['source__outputs'] for d in D])
br=np.load('/work/breeds.npy')
w=np.load('/work/weights.npz'); A=w['fc1_w']; b=w['fc1_b']; B=w['fc2_w']
np.savez('/work/measured.npz',G=G,H=H,L=L,breeds=br)
print('Source predictions and logits')
for i in range(36):
    print(i,int(br[i]),int(L[i].argmax()),np.round(L[i],2))
print('Feature norms mean/std',np.linalg.norm(G,axis=1).mean(),np.linalg.norm(G,axis=1).std())
print('Feature within-breed spreads and centroid norms')
M=np.array([G[br==i].mean(0) for i in range(16)])
for i in range(16):
    Gi=G[br==i]
    print(i,'centroid norm',round(np.linalg.norm(M[i]),2),
          'rms distance',round(np.sqrt(np.mean(np.sum((Gi-M[i])**2,axis=1))),2))
np.save('/work/centroids.npy',M)
c=M[8]-np.mean(M[9:12],axis=0)
c/=np.linalg.norm(c)
print('Centroid projections onto target-minus-close direction')
print(np.round(M@c,2))
print('fc1 hidden activity: min/max mean',H.mean(0).min(),H.mean(0).max())
eligible=np.where(B.argmax(0)==3)[0]
order=eligible[np.argsort(np.mean(H[:,eligible],axis=0))]
print('Destination-preferring neurons, least measured activity first')
for j in order:
    print(int(j),'B',np.round(B[:,j],3),'hmean',round(H[:,j].mean(),3),
          'hmax',round(H[:,j].max(),3),'nonzero',int(np.count_nonzero(H[:,j])),
          'row norm',round(np.linalg.norm(A[j]),3),'bias',round(float(b[j]),3))
print('B3-B2 summary',np.quantile(B[3]-B[2],[0,.1,.5,.9,1]))
