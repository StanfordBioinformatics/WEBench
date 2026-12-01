# WHY: Inspect weight-only statistics and spectra to choose a compression mechanism.
import os, numpy as np
from scipy.linalg import svdvals
print(type(W), list(W.keys()))
os.makedirs('/work', exist_ok=True)
np.savez('/work/source_weights.npz', **{k:np.asarray(v) for k,v in W.items()})
for l in range(1,7):
    w=np.asarray(W[f'conv{l}_w'],dtype=np.float64)
    s=np.asarray(W[f'bn{l}_gamma'])/np.sqrt(np.asarray(W[f'bn{l}_var'])+1e-5)
    b=s*(np.asarray(W[f'conv{l}_b'])-np.asarray(W[f'bn{l}_mean']))+np.asarray(W[f'bn{l}_beta'])
    a=(w*s[:,None,None,None]).reshape(len(s),-1)
    sv=svdvals(a)
    print('layer',l,'effective weight norm',np.linalg.norm(a),'row norm quantiles',np.quantile(np.linalg.norm(a,axis=1),[0,.1,.5,.9,1]),
          'effective bias quantiles',np.quantile(b,[0,.1,.5,.9,1]))
    print('  spectrum',np.round(sv[:24],3),'energy top16',sum(sv[:16]**2)/sum(sv**2))
    print('  bn gamma,beta,mean,var',*[np.round(np.quantile(np.asarray(W[f'bn{l}_{k}']),[0,.25,.5,.75,1]),3) for k in ['gamma','beta','mean','var']])
A=np.asarray(W['fc1_w'],dtype=np.float64)
sv=svdvals(A)
print('fc1 spectrum',np.round(sv,3))
print('fc1 bias quantiles',np.quantile(W['fc1_b'],[0,.1,.5,.9,1]))
print('fc2 spectrum',np.round(svdvals(W['fc2_w']),3))
