# WHY: Measure weight-space structure and batch-normalization parameters to guide an algebraic compression.
import numpy as np
from scipy.special import ndtr
D=np.load('/work/folded.npz'); A=D['A']; F=D['F']; b=D['b']
K=A.reshape(128,128,7)
S=K.sum(axis=2)
Fn=F/np.linalg.norm(F,axis=0)[None,:]
def inspect(name,M):
    norm=np.linalg.norm(M,axis=1)
    C=(M@M.T)/norm[:,None]/norm[None,:]
    np.fill_diagonal(C,-2)
    sv=np.linalg.svd(M,compute_uv=False)
    en=np.cumsum(sv**2)/np.sum(sv**2)
    print(name,'nearest cosine',np.round(np.quantile(C.max(1),[0,.1,.5,.9,1]),4),
          'energy ranks 7/14/28/56',np.round(en[[6,13,27,55]],4))
    print('conv/fc nearest agree',(C.argmax(1)==(Fn.T@Fn-np.eye(128)*3).argmax(1)).mean())
inspect('raw',A)
inspect('sum spatial',S)
print('spatial constant fraction',np.linalg.norm(S)**2/(7*np.linalg.norm(A)**2))
print('per-position gram',np.round(np.einsum('ick,icl->kl',K,K)/np.linalg.norm(A)**2,3))
for l in [5,6]:
    print('BN',l,'beta',np.round(np.quantile(W[f'bn{l}_beta'],[0,.1,.25,.5,.75,.9,1]),4))
print('fc1 bias quantiles',np.quantile(W['fc1_b'],[0,.1,.5,.9,1]))
# Compare filter similarities with similarities after one preceding weight map.
s5=np.asarray(W['bn5_gamma'],dtype=np.float64)/np.sqrt(np.asarray(W['bn5_var'],dtype=np.float64)+1e-5)
B5=np.asarray(W['conv5_w'],dtype=np.float64).reshape(128,-1)*s5[:,None]
G=B5@B5.T
G=G/np.sqrt(np.diag(G))[:,None]/np.sqrt(np.diag(G))[None,:]
eig,U=np.linalg.eigh(G)
for rho in [0,.5,1]:
    cov=(1-rho)*np.eye(128)+rho*G
    eig,U=np.linalg.eigh(cov)
    T=U*np.sqrt(np.maximum(eig,0))[None,:]
    P=np.einsum('ick,cd->idk',K,T).reshape(128,-1)
    inspect('prev-map rho '+str(rho),P)
C0=A@A.T; C0=C0/np.sqrt(np.diag(C0))[:,None]/np.sqrt(np.diag(C0))[None,:]
Cf=Fn.T@Fn
mask=np.triu(np.ones((128,128),bool),1)
print('incoming/outgoing correlation',np.corrcoef(C0[mask],Cf[mask])[0,1])
print('fc2 singular values',np.linalg.svd(W['fc2_w'],compute_uv=False))
np.savez('/work/weight_structure.npz',G5=G)
