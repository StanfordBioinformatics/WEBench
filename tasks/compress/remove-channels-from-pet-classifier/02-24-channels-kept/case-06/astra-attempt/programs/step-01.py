# WHY: Inspect weight geometry and singular spectra without evaluating the network on inputs.
import numpy as np
from scipy.linalg import svdvals
print(type(W), list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f'conv{l}_w'],dtype=np.float64)
    s=np.asarray(W[f'bn{l}_gamma'])/np.sqrt(np.asarray(W[f'bn{l}_var'])+1e-5)
    b=s*(np.asarray(W[f'conv{l}_b'])-np.asarray(W[f'bn{l}_mean']))+np.asarray(W[f'bn{l}_beta'])
    f=(w*s[:,None,None,None]).reshape(w.shape[0],-1)
    norms=np.linalg.norm(f,axis=1)
    print(l, 'norm range', np.percentile(norms,[0,10,50,90,100]), 'folded bias',np.percentile(b,[0,10,50,90,100]))
    if l==6:
        q=f/norms[:,None]
        corr=q@q.T
        np.fill_diagonal(corr,-2)
        print('nearest cosine',np.percentile(corr.max(axis=1),[0,10,25,50,75,90,100]))
        print('kernel singular values',svdvals(f))
        print('BN gamma',np.percentile(W['bn6_gamma'],[0,25,50,75,100]))
        print('BN beta',np.percentile(W['bn6_beta'],[0,25,50,75,100]))
        np.savez('/work/folded.npz',f=f,b=b)
a=np.asarray(W['fc1_w'],dtype=np.float64)
print('fc1 singular values',svdvals(a))
print('fc1 column norms',np.percentile(np.linalg.norm(a,axis=0),[0,10,50,90,100]))
print('fc2 singular values',svdvals(W['fc2_w']))
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
