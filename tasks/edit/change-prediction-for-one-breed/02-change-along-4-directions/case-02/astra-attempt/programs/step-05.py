# WHY: Summarize EXECUTE measurements and weight geometry without running a network.
import numpy as np
D=[np.load('/work/pass_%d.npz'%i) for i in (1,2,3)]
print('keys',D[0].files)
G=np.concatenate([d['source__features'] for d in D])
H=np.concatenate([d['source__hidden'] for d in D])
L=np.concatenate([d['source__outputs'] for d in D])
w=np.load('/work/head.npz')
breeds=np.r_[np.full(4,14),w['close_breeds'],w['unrelated_breeds']].astype(int)
np.savez('/work/measured.npz',G=G,H=H,L=L,breeds=breeds)
M=np.stack([G[breeds==i].mean(0) for i in range(16)])
C=np.stack([np.cov(G[breeds==i],rowvar=False) for i in range(16)])
np.savez('/work/summaries.npz',means=M,within_covariances=C,
         global_covariance=np.cov(G,rowvar=False),
         hidden_mean=H.mean(0),logit_mean=L.mean(0))
print('source predictions, by breed')
for i in range(16):
    k=breeds==i
    print(i,'p0',L[k].argmax(1).tolist(),
          'mean logits',np.round(L[k].mean(0),2),
          'feature norm mean',round(np.linalg.norm(G[k],axis=1).mean(),2))
print('target features norm range',np.linalg.norm(G[:4],axis=1))
print('feature coordinate mean/SD quantiles')
print(np.quantile(G.mean(0),[0,.1,.25,.5,.75,.9,1]))
print(np.quantile(G.std(0),[0,.1,.25,.5,.75,.9,1]))
mt=M[14]; mc=M[[12,13,15]].mean(0); d=mt-mc
print('target mean norm / close norm / contrast norm',np.linalg.norm(mt),np.linalg.norm(mc),np.linalg.norm(d))
print('mean pairwise cosines with target')
print(np.round(M@mt/(np.linalg.norm(M,axis=1)*np.linalg.norm(mt)),3))
print('within-breed total variances',np.round(np.trace(C,axis1=1,axis2=2),2))
A=w['fc1_w']; b=w['fc1_b']; B=w['fc2_w']
gap=np.min(B[2]-B[[0,1,3]],axis=0)
print('most destination-selective output columns')
for j in np.argsort(gap)[-16:][::-1]:
    print(int(j),'gap',round(gap[j],4),'fc2',np.round(B[:,j],4),
          'row_norm',round(np.linalg.norm(A[j]),4),
          'positive_row_norm',round(np.linalg.norm(np.maximum(A[j],0)),4),
          'mean_h',round(H[:,j].mean(),3))
print('number of globally inactive fc1 units',np.sum((A<=0).all(1)&(b<=0)))
