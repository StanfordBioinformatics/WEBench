# WHY: Summarize EXECUTE results and decompose weight-derived class kernels into spatial components, without evaluating any network in Python.
import numpy as np
from scipy.special import softmax
from scipy.stats import skew
w=np.load('/work/weights.npz'); paths=np.load('/work/paths.npz')
outs=[]
for n in range(1,6):
    z=np.load(f'/work/pass_{n}.npz')
    print('Pass',n,'keys',list(z.keys()))
    a=z['source__outputs']; outs.append(a)
    print('top counts',np.bincount(a.argmax(1),minlength=16))
out=np.concatenate(outs)
print('mean probability',np.round(softmax(out,axis=1).mean(0),3))
print('best margin',np.round(np.array([np.max(out[:,j]-np.max(np.delete(out,j,1),axis=1)) for j in range(16)]),2))
C=w['conv3_w']; A=C.reshape(96,-1)
components={'whole':C,'spatialmean':np.broadcast_to(C.mean((2,3),keepdims=True),C.shape),
            'center':C[:,:,1:2,1:2],
            'surround':C*(1-np.eye(3)[1][:,None]*np.eye(3)[1][None,:]),
            'spatialdetail':C-C.mean((2,3),keepdims=True)}
for key in ['signed0.5','relu_steps0.5']:
    p=paths[key]; p=p-p.mean(0); p/=np.linalg.norm(p,axis=1,keepdims=True)
    print('\nPath',key)
    for nm,c in components.items():
        a=p@c.reshape(96,-1)
        print(nm,'mean/norm/negative-to-positive-energy/skew')
        print(np.round(np.c_[a.mean(1),np.linalg.norm(a,axis=1),
              np.sum(np.minimum(a,0)**2,1)/(np.sum(np.maximum(a,0)**2,1)+1e-9),skew(a,axis=1)],3))
# Compare conv3 row covariance to unchanged conv4 channel couplings.
S=np.zeros((96,96))
for g in range(4): S[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
R=A@A.T; norms=np.sqrt(R.diagonal())
R=R/norms[:,None]/norms[None,:]
print('corr conv4 symmetric with conv3 row similarity',
      np.corrcoef((S+S.T)[~np.eye(96,dtype=bool)],R[~np.eye(96,dtype=bool)])[0,1])
