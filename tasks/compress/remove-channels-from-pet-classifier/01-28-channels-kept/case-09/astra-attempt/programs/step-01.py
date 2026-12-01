# WHY: Inspect the supplied weights and algebraic redundancy in layer 6 without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f'conv{l}_w'],dtype=np.float64)
    gam=np.asarray(W[f'bn{l}_gamma'])
    var=np.asarray(W[f'bn{l}_var'])
    print(l,w.shape,"weight min/max/std",w.min(),w.max(),w.std(),
          "gamma",np.quantile(gam,[0,.1,.5,.9,1]),
          "var",np.quantile(var,[0,.1,.5,.9,1]))
s=np.asarray(W['bn6_gamma'],dtype=np.float64)/np.sqrt(np.asarray(W['bn6_var'],dtype=np.float64)+1e-5)
A=np.asarray(W['conv6_w'],dtype=np.float64).reshape(128,-1)*s[:,None]
b=(np.asarray(W['conv6_b'])-np.asarray(W['bn6_mean']))*s+np.asarray(W['bn6_beta'])
F=np.asarray(W['fc1_w'],dtype=np.float64)
for name,M in [('conv6',A),('fc1',F)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,'singular values',sv)
print('folded norms',np.quantile(np.linalg.norm(A,axis=1),[0,.1,.5,.9,1]))
print('folded bias',np.quantile(b,[0,.1,.5,.9,1]))
print('fc1 col norms',np.quantile(np.linalg.norm(F,axis=0),[0,.1,.5,.9,1]))
An=A/np.linalg.norm(A,axis=1)[:,None]
C=An@An.T
np.fill_diagonal(C,-2)
print('conv6 nearest cosines',np.quantile(C.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print('nearest neighbor indices',np.argmax(C,axis=1))
os.makedirs('/work',exist_ok=True)
np.savez('/work/folded.npz',A=A,b=b,F=F,fb=np.asarray(W['fc1_b'],dtype=np.float64))
