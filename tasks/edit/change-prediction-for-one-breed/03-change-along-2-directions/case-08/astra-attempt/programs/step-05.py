# WHY: Analyze EXECUTE measurements and fixed head weights; no fitting or network execution.
import numpy as np
P=[np.load('/work/pass_%d.npz'%i) for i in (1,2,3)]
print('keys',P[0].files)
G=np.concatenate([p['source__features'] for p in P])
H=np.concatenate([p['source__hidden'] for p in P])
L=np.concatenate([p['source__outputs'] for p in P])
w=np.load('/work/weights.npz')
breeds=np.r_[np.full(4,15),w['close_breeds'],w['unrelated_breeds']].astype(int)
np.savez('/work/measured.npz',G=G,H=H,L=L,breeds=breeds)
for b in [15,12,13,14]+list(range(12)):
    m=breeds==b
    print('breed',b,'pred',L[m].argmax(1),'logits',np.round(L[m],2),
          'feature norms',np.round(np.linalg.norm(G[m],axis=1),2))
mu=G.mean(0); mt=G[:4].mean(0); mc=G[4:12].mean(0)
print('features min max',G.min(),G.max(),'mean norm',np.linalg.norm(mu))
print('target-close mean dist',np.linalg.norm(mt-mc))
print('within group rms',*[np.sqrt(np.mean(np.sum((a-a.mean(0))**2,axis=1))) for a in [G[:4],G[4:12],G[12:]]])
F=w['fc2_w']; A=w['fc1_w']
margin=F[1]-np.max(F[[0,2,3]],axis=0)
inds=np.argsort(margin)[-20:][::-1]
for j in inds:
    print('unit',j,'fc2',np.round(F[:,j],4),'row norm',round(np.linalg.norm(A[j]),4),
          'hidden mean/max',round(H[:,j].mean(),3),round(H[:,j].max(),3))
print('head most negative bias units',np.argsort(w['fc1_b'])[:10])
