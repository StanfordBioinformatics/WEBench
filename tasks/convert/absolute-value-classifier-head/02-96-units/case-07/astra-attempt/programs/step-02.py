# WHY: Find box-certified affine units and weight-only redundancy; no feature-vector evaluation.
import numpy as np
from scipy.sparse.csgraph import connected_components
z=np.load('/work/source_arrays.npz')
w,b,a,lo,hi=[z[k] for k in ['w','b','a','lo','hi']]
u=np.column_stack((w,b))
s=np.linalg.norm(u,axis=1)
un=u/s[:,None]
cos=un@un.T
adj=np.abs(cos)>.999
nc,lab=connected_components(adj,directed=False)
lower=np.maximum(w,0)@lo+np.minimum(w,0)@hi+b
upper=np.maximum(w,0)@hi+np.minimum(w,0)@lo+b
fixed=np.flatnonzero((lower>=0)|(upper<=0))
print('Certified fixed-sign units:',len(fixed))
for i in fixed:
    print(i,'bounds',lower[i],upper[i],'output norm',np.linalg.norm(a[:,i]))
print('Groups with abs cosine > .999:')
pairs=[]
for k in range(nc):
    ids=np.flatnonzero(lab==k)
    if len(ids)>1:
        orient=np.sign(un[ids]@un[ids[0]])
        coeff=a[:,ids]*s[ids]
        print(ids.tolist(),'orientation',orient.astype(int).tolist(),
              'abs coefficient sum norm',np.linalg.norm(coeff.sum(axis=1)),
              'sum individual norms',np.linalg.norm(coeff,axis=0).sum())
        pairs.append(ids)
print('Component count:',nc)
print('Singletons not fixed:',[int(i) for i in range(128) if np.sum(lab==lab[i])==1 and i not in fixed])
print('Bias-dominant units:')
for i in range(128):
    if abs(b[i]) > 1.5*np.linalg.norm(w[i]):
        print(i,'bias',b[i],'Wnorm',np.linalg.norm(w[i]),'box bounds',lower[i],upper[i])
np.savez('/work/structure.npz',labels=lab,lower=lower,upper=upper)
