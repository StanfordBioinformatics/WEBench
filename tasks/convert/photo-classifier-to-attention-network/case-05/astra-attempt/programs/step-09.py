# WHY: Inspect rectifier weight-direction redundancy and readout geometry without evaluating a network.
import numpy as np
from scipy.linalg import svd
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
F=np.load('/work/two_stage_factors.npz')
KG=np.load('/work/kernel_geometry.npz')
U=F['U']; H=KG['H']
a=U.copy()
an=a/np.linalg.norm(a,axis=1,keepdims=True)
corr=an@an.T
np.fill_diagonal(corr,0)
print('Late rectifier nearest absolute row cosines',np.quantile(np.max(abs(corr),axis=1),[0,.1,.25,.5,.75,.9,1]))
print('Centered readout row sums',H.sum(1))
print('Centered readout row norms',np.linalg.norm(H,axis=1))
print('Conv6 bias cancellation residual quantiles',np.quantile(W['conv6_b']+G['D6']@G['m5'],[0,.1,.5,.9,1]))
print('Conv2 bias cancellation residual quantiles',np.quantile(W['conv2_b']+G['D2']@G['m1'],[0,.1,.5,.9,1]))
print('Factor coefficient norms early',np.linalg.norm(F['Ce'].reshape(5,-1),axis=1))
print('Factor coefficient norms late',np.linalg.norm(F['Cl'].reshape(5,-1),axis=1))
# Linear-operator row norms, used only as a geometric scaling diagnostic.
A=F['A']
op=F['Cl'][0][None,None]*np.eye(64)[:,:,None,None]
op=op+np.einsum('hpq,hab->pqab',A[4:],F['Cl'][1:])
rowenergy=np.mean(np.einsum('oa,pqab,oc,pqcb->po',U,op,U,op,optimize=True),axis=0)
print('Late operator row-norm proxy',np.quantile(np.sqrt(rowenergy),[0,.1,.5,.9,1]))
np.save('/work/late_row_norm_proxy.npy',np.sqrt(rowenergy))
