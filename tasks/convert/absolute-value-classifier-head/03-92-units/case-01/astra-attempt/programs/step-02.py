# WHY: Analyze split/cancelling units using weights and supplied-data summary statistics only.
import numpy as np
from scipy.sparse.csgraph import connected_components
D=np.load('/work/source_arrays.npz'); S=np.load('/work/moments.npz')
B,b,A,c,lo,hi=[D[k] for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi']]
mu,cov=S['mean'],S['cov']
P=np.column_stack([B,b]); scale=np.linalg.norm(P,axis=1); U=P/scale[:,None]
K=U@U.T
n,labels=connected_components(np.abs(K)>0.999, directed=False)
means=B@mu+b
sd=np.sqrt(np.einsum('ij,jk,ik->i',B,cov,B))
an=np.linalg.norm(A,axis=0)
print('component count:',n)
print('non-singleton components:')
for k in range(n):
    g=np.flatnonzero(labels==k)
    if len(g)==1: continue
    signs=np.sign(K[g[0],g])
    aa=A[:,g]*scale[g]
    print('group',g.tolist(),'orient',signs.astype(int).tolist(),
          'sumA',round(np.linalg.norm(aa.sum(axis=1)),6),
          'sum norms',round(np.linalg.norm(aa,axis=0).sum(),6),
          'output cosine',round(float(aa[:,0]@aa[:,1]/np.linalg.norm(aa[:,0])/np.linalg.norm(aa[:,1])),6),
          'mean/sd',np.round(means[g]/sd[g],3))
print('all units ordered by |mean/sd|:')
for i in np.argsort(-np.abs(means/sd)):
    print(int(i),'b',round(float(b[i]),4),'mean',round(float(means[i]),4),
          'sd',round(float(sd[i]),4),'ratio',round(float(means[i]/sd[i]),4),
          'output norm',round(float(an[i]),5),'component',int(labels[i]))
np.savez('/work/geometry.npz',labels=labels,scale=scale,means=means,sd=sd)
