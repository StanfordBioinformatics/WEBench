# WHY: Inspect weight statistics, spectra, and channel similarities to choose a weight-only compression design.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f'conv{l}_w'],dtype=np.float64)
    gam=np.asarray(W[f'bn{l}_gamma'],dtype=np.float64)
    var=np.asarray(W[f'bn{l}_var'],dtype=np.float64)
    beta=np.asarray(W[f'bn{l}_beta'],dtype=np.float64)
    b=np.asarray(W[f'conv{l}_b'],dtype=np.float64)
    mean=np.asarray(W[f'bn{l}_mean'],dtype=np.float64)
    scale=gam/np.sqrt(var+1e-5)
    f=(w*scale[:,None,None,None]).reshape(w.shape[0],-1)
    fb=scale*(b-mean)+beta
    s=np.linalg.svd(f,compute_uv=False)
    c=f@f.T/(np.linalg.norm(f,axis=1)[:,None]*np.linalg.norm(f,axis=1)[None,:])
    np.fill_diagonal(c,-2)
    print('\nL',l,'raw norm',np.linalg.norm(w),'folded norm',np.linalg.norm(f))
    print('scale range',np.quantile(scale,[0,.1,.5,.9,1]),'bias range',np.quantile(fb,[0,.1,.5,.9,1]))
    print('nearest cos quantiles',np.quantile(c.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print('singular',s[:40].round(4),'last',s[-5:].round(6))
for n in ['fc1_w','fc2_w']:
    f=np.asarray(W[n],dtype=np.float64)
    s=np.linalg.svd(f,compute_uv=False)
    print('\n',n,'norm',np.linalg.norm(f),'singular',s.round(5))
np.savez('/work/source_weights.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
