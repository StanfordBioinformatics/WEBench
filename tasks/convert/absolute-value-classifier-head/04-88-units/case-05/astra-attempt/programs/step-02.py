# WHY: Analyze aligned weight groups and their algebraic absolute-value coefficients, without evaluating inputs.
import numpy as np
from scipy.sparse.csgraph import connected_components
s=np.load('/work/source_arrays.npz')
w,b,a=[s[k] for k in ['src_W','src_b','src_A']]
z=np.c_[w,b]; norms=np.linalg.norm(z,axis=1); u=z/norms[:,None]
sim=u@u.T
n,labels=connected_components(np.abs(sim)>.999, directed=False)
print('group count',n)
groups=[]
for g in range(n):
    ids=np.flatnonzero(labels==g)
    groups.append(ids)
    aa=a[:,ids]*norms[ids]
    cout=aa.sum(axis=1)
    signs=np.sign(u[ids]@u[ids[0]])
    if len(ids)>1:
        print('pair',ids,'signs',signs.astype(int),
              'norms',np.round(norms[ids],5),
              'scaled-output norms',np.round(np.linalg.norm(aa,axis=0),6),
              'sum norm',np.linalg.norm(cout),
              'relative cancellation',np.linalg.norm(cout)/np.linalg.norm(aa,axis=0).sum(),
              'out cosine',float(aa[:,0]@aa[:,1]/(np.linalg.norm(aa[:,0])*np.linalg.norm(aa[:,1]))))
print('singletons:')
for ids in groups:
    if len(ids)==1:
        i=ids[0]
        print(i,'Wnorm',round(np.linalg.norm(w[i]),5),'b',round(float(b[i]),5),
              'outnorm',round(float(np.linalg.norm(a[:,i])),5),
              'product',round(float(np.linalg.norm(w[i])*np.linalg.norm(a[:,i])),5))
np.save('/work/group_labels.npy',labels)
# Permitted summary statistics of supplied features.
x=s['calibration']; mu=x.mean(axis=0); xc=x-mu
cov=xc.T@xc/(len(x)-1)
np.savez('/work/feature_summary.npz',mean=mu,cov=cov)
print('mean feature norm',np.linalg.norm(mu),'cov trace',np.trace(cov))
