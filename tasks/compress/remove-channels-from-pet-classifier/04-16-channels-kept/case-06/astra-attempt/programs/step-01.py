# WHY: Inspect weight shapes, BN scales, filter similarity, and matrix spectra to find weight-only compression structure.
import numpy as np, os
os.makedirs('/work',exist_ok=True)
print(type(W))
print(list(W.keys()))
np.savez('/work/source_weights.npz', **{k:np.asarray(v) for k,v in W.items()})
for l in range(1,7):
    w=np.asarray(W[f'conv{l}_w'],dtype=float)
    g=np.asarray(W[f'bn{l}_gamma'],dtype=float)
    v=np.asarray(W[f'bn{l}_var'],dtype=float)
    beta=np.asarray(W[f'bn{l}_beta'],dtype=float)
    mu=np.asarray(W[f'bn{l}_mean'],dtype=float)
    bias=np.asarray(W[f'conv{l}_b'],dtype=float)
    s=g/np.sqrt(v+1e-5)
    f=w.reshape(len(g),-1)*s[:,None]
    b=(bias-mu)*s+beta
    sv=np.linalg.svd(f,compute_uv=False)
    norms=np.linalg.norm(f,axis=1)
    cos=f@f.T/(norms[:,None]*norms[None,:])
    np.fill_diagonal(cos,-2)
    print('layer',l, 'shape',w.shape)
    print('gamma min/med/max',np.quantile(g,[0,.5,1]), 'beta',np.quantile(beta,[0,.5,1]),
          'var',np.quantile(v,[0,.5,1]))
    print('folded norm',np.quantile(norms,[0,.25,.5,.75,1]),'folded bias',np.quantile(b,[0,.25,.5,.75,1]))
    print('SV first 24',np.round(sv[:24],5),'energy16',np.sum(sv[:16]**2)/np.sum(sv**2))
    print('max cos quantiles',np.quantile(cos.max(1),[0,.25,.5,.75,1]))
for k in ['fc1_w','fc2_w']:
    m=np.asarray(W[k],dtype=float)
    s=np.linalg.svd(m,compute_uv=False)
    print(k,'norm',np.linalg.norm(m),'SV',np.round(s,5))
    print('bias',np.quantile(np.asarray(W[k.replace('_w','_b')]),[0,.25,.5,.75,1]))
