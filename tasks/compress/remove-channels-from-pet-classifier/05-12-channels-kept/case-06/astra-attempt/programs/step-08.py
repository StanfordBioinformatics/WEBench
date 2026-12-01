# WHY: Form a classifier-aware quadratic metric solely from fixed fc2 weights, and inspect parameter-tensor contractions in that metric.
import sys,numpy as np
sys.path.insert(0,'/work')
from tensor_compress import TensorFactorizer
f=TensorFactorizer()
B=f.Z['fc2_w']
B=B-B.mean(axis=0,keepdims=True)
D=B.T@B
Q=D+np.diag(np.diag(D))
Q/=np.trace(Q)/128
e,V=np.linalg.eigh(Q)
S=(V*np.sqrt(e)[None,:])@V.T
Si=(V/np.sqrt(e)[None,:])@V.T
q=f.H[2].sum(1)
print('metric eigenvalue range',e.min(),e.max())
print('quadratic trace squared norm: plain, classifier metric',q@q,q@Q@q)
geo=np.load('/work/pooled_weight_geometry.npz')
G=geo['G']
for n in [1,2,3,4]:
    H=S@f.H[n]
    E=H@np.mean(G**n,axis=0)@H.T
    sv=np.maximum(np.linalg.eigvalsh(E)[::-1],0)
    print('metric tensor',n,'weighted norm',f.weights[n]*np.trace(E),'rank12 fraction',sv[:12].sum()/sv.sum())
np.savez('/work/classifier_metric.npz',Q=Q,S=S,Si=Si)
