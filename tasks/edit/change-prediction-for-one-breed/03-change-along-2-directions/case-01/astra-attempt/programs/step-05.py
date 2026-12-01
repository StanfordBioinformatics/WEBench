# WHY: Summarize EXECUTE measurements and inspect weight-only choices for a low-rank gate.
import numpy as np
w=np.load('/work/weights.npz')
r=[np.load('/work/pass_%d.npz'%i) for i in (1,2,3)]
g=np.concatenate([a['source__features'] for a in r])
h=np.concatenate([a['source__hidden'] for a in r])
out=np.concatenate([a['source__outputs'] for a in r])
breeds=np.r_[np.repeat(12,4),w['close_breeds'],w['unrelated_breeds']].astype(int)
np.savez('/work/source_measurements.npz',g=g,h=h,outputs=out,breeds=breeds)
means=np.array([g[breeds==i].mean(0) for i in range(16)])
covs=np.array([np.cov(g[breeds==i],rowvar=False) for i in range(16)])
np.savez('/work/moments.npz',means=means,covs=covs,
         all_mean=g.mean(0),all_cov=np.cov(g,rowvar=False))
np.set_printoptions(precision=3,suppress=True)
print("source: breed, prediction, logits")
for b,o in zip(breeds,out):
    print(b,int(o.argmax()),o)
print('feature mean norms by breed',np.linalg.norm(means,axis=1))
print('feature mean norm / mean std',np.linalg.norm(g.mean(0)), np.sqrt(np.trace(np.cov(g,rowvar=False))))
print('target distances to breed means',np.linalg.norm(means-means[12],axis=1))
print('within-breed rms',np.sqrt(np.trace(covs,axis1=1,axis2=2)))
C=w['fc2_w']; A=np.c_[w['fc1_w'],w['fc1_b']]
gap=C[1]-np.max(C[[0,2,3]],axis=0)
rowbound=np.linalg.norm(A,axis=1)
good=np.where(gap>0)[0]
order=good[np.argsort(-(gap[good]/rowbound[good]))]
print('weight-only gate candidates: index, minimum destination gap, incoming norm, centered output column')
for j in order[:16]:
    print(j,gap[j],rowbound[j],C[:,j]-C[:,j].mean())
print('fc1 singular values',np.linalg.svd(w['fc1_w'],compute_uv=False)[::8])
