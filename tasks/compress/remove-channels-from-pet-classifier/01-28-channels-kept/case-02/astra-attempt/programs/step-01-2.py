# WHY: Inspect folded convolution weights and spectra, without running a network or fitting to behavior.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W), list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f'conv{l}_w'],dtype=np.float64)
    scale=np.asarray(W[f'bn{l}_gamma'],dtype=np.float64)/np.sqrt(np.asarray(W[f'bn{l}_var'],dtype=np.float64)+1e-5)
    f=(w*scale[:,None,None,None]).reshape(w.shape[0],-1)
    fb=scale*(W[f'conv{l}_b']-W[f'bn{l}_mean'])+W[f'bn{l}_beta']
    s=np.linalg.svd(f,compute_uv=False)
    norms=np.linalg.norm(f,axis=1)
    c=f@f.T/(norms[:,None]*norms[None,:])
    np.fill_diagonal(c,-2)
    print('\nL',l,'raw norm',np.linalg.norm(w),'folded norm',np.linalg.norm(f))
    print('scale quantiles',np.quantile(scale,[0,.1,.5,.9,1]))
    print('bias quantiles',np.quantile(fb,[0,.1,.5,.9,1]))
    print('nearest cosine quantiles',np.quantile(c.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print('singular',s[:40].round(4),'last',s[-5:].round(6))
for n in ['fc1_w','fc2_w']:
    s=np.linalg.svd(np.asarray(W[n],dtype=np.float64),compute_uv=False)
    print('\n',n,'singular',s.round(5))
np.savez('/work/source_weights.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
