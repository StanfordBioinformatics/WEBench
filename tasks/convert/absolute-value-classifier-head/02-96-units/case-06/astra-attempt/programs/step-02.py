# WHY: Identify algebraic merge/cancellation mechanisms using weights and permitted mean/covariance summaries.
import numpy as np
from scipy.sparse.csgraph import connected_components
w=W['src_W']; b=W['src_b']; a=W['src_A']; c=W['src_c']
z=np.load('/work/weight_inspection.npz'); s=np.load('/work/summary.npz')
u=z['u']; norm=z['norm']; dist=z['dist']; un=z['un']
mu=s['mu']; cov=s['cov']
n,labels=connected_components(dist<0.02,directed=False)
groups=[np.where(labels==k)[0] for k in range(n)]
print('Number of near-collinear groups',n)
for g in groups:
    if len(g)>1:
        aa=a[:,g]*norm[g]
        print('group',g.tolist(),'orientation',np.sign(un[g]@un[g[0]]).astype(int).tolist(),
              'output cos',np.round((aa.T@aa)/(np.linalg.norm(aa,axis=0)[:,None]*np.linalg.norm(aa,axis=0)[None,:]),5).tolist(),
              'abs-sum strength',np.linalg.norm(aa.sum(axis=1)),
              'total strength',np.linalg.norm(aa,axis=0).sum())
m=w@mu+b
sd=np.sqrt(np.einsum('ij,jk,ik->i',w,cov,w))
print('Units ordered by absolute mean / standard deviation')
for i in np.argsort(-np.abs(m)/sd):
    print(int(i),'b',round(float(b[i]),5),'mean',round(float(m[i]),5),
          'sd',round(float(sd[i]),5),'z',round(float(m[i]/sd[i]),4),
          'A norm',round(float(np.linalg.norm(a[:,i])),5),
          'box',np.round([z['mn'][i],z['mx'][i]],3).tolist())
np.savez('/work/groups.npz',labels=labels,mean=m,sd=sd)
