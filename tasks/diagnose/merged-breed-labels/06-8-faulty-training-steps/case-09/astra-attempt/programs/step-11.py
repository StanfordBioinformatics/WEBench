# WHY: Measure incoming/outgoing weight-energy consistency as another weight-only diagnostic.
import numpy as np
w=np.load('/work/source_weights.npz'); A=w['fc1_w']; V=w['fc2_w']; b=w['fc1_b']
U=np.load('/work/head_svd.npz')['U']
p=np.sum((A-A.mean(1,keepdims=True))**2,axis=1)
v=V-V.mean(0)
q=np.sum(v*v,axis=0)
print('incoming/outgoing energy correlation',np.corrcoef(p,q)[0,1])
for k in [0,6,10]:
    D=np.column_stack([np.ones(128),p,p*p,A.mean(1),b,V.mean(0),U[:,:k],v.T])
    co=np.linalg.lstsq(D,q,rcond=None)[0]
    rr=q-D@co
    cov=np.linalg.pinv(D.T@D)*(rr@rr)/(128-np.linalg.matrix_rank(D))
    print('k',k,'resid std',rr.std(),'coeff / 2',np.round(co[-12:]/2,5),
          'SE/2',np.round(np.sqrt(np.diag(cov))[-12:]/2,5))
print('bias-based class alignment after incoming norm controls')
for k in [0,6,10]:
    D=np.column_stack([np.ones(128),p,p*p,A.mean(1),V.mean(0),U[:,:k],v.T])
    co=np.linalg.lstsq(D,b,rcond=None)[0]
    print(k,np.round(co[-12:],5))
