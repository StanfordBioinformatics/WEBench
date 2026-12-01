# WHY: Examine weight-only joint structure and stored BN parameters; no inputs or network activations are computed.
import numpy as np
W=np.load('/work/source_weights.npz')
for l in [5,6]:
    for n in ['gamma','beta','mean','var']:
        a=W[f'bn{l}_{n}']
        print(f'bn{l}_{n}',np.quantile(a,[0,.1,.25,.5,.75,.9,1]).round(5))
A=W['conv6_w'].reshape(128,-1)*(W['bn6_gamma']/np.sqrt(W['bn6_var']+1e-5))[:,None]
B=W['fc1_w']
for name,F in [('incoming',A),('outgoing',B.T)]:
    N=F/np.linalg.norm(F,axis=1,keepdims=True)
    C=N@N.T
    np.fill_diagonal(C,-2)
    order=np.argsort(-C.max(1))
    print(name,'top cosine pairs',[(int(i),int(np.argmax(C[i])),round(float(C[i].max()),3)) for i in order[:20]])
    print(name,'row norms',np.quantile(np.linalg.norm(F,axis=1),[0,.1,.5,.9,1]))
C=A@A.T
C/=np.sqrt(C.diagonal()[:,None]*C.diagonal()[None,:])
D=B.T@B
D/=np.sqrt(D.diagonal()[:,None]*D.diagonal()[None,:])
i,j=np.triu_indices(128,1)
print('incoming/outgoing cosine correlation',np.corrcoef(C[i,j],D[i,j])[0,1])
print('fc1 bias quantiles',np.quantile(W['fc1_b'],[0,.1,.5,.9,1]))
print('fc2 bias quantiles',np.quantile(W['fc2_b'],[0,.1,.5,.9,1]))
for name,F in [('fc1_conv6_product',B@A),('fc2_fc1',W['fc2_w']@B)]:
    s=np.linalg.svd(F,compute_uv=False)
    print(name,'singular',s[:40].round(4))
    print('energy retained',[(k,float(np.sum(s[:k]**2)/np.sum(s**2))) for k in [10,14,20,28]])
# Spatial structure of the layer-6 kernel.
T=A.reshape(128,128,7)
s=np.linalg.svd(T.reshape(-1,7),compute_uv=False)
print('vertical spatial singulars',s.round(5))
print('vertical mean fraction',float(np.linalg.norm(T.mean(2,keepdims=True)*np.ones((1,1,7)))**2/np.linalg.norm(T)**2))
