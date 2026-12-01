# WHY: Measure weight separability, spatial concentration, and channel geometry; no inputs or activations are used.
import numpy as np
w=np.load('/work/source_weights.npz')
for i in range(1,7):
    a=w[f'conv{i}_w']; co,ci,kh,kw=a.shape
    dc=a.sum((2,3))
    us,s,vs=np.linalg.svd(a.reshape(co*ci,kh*kw),full_matrices=False)
    print('\nCONV',i)
    print('spatial singular energy',np.round(np.cumsum(s*s)[:8]/(s*s).sum(),3))
    print('leading spatial patterns',np.round(vs[:min(3,len(s))].reshape(-1,kh,kw),3))
    print('DC norm / full norm',round(np.linalg.norm(dc)/np.linalg.norm(a),3))
    print('bias',np.round(w[f'conv{i}_b'][:32],3))
    flat=a.reshape(co,-1); flat/=np.linalg.norm(flat,axis=1)[:,None]
    corr=flat@flat.T; np.fill_diagonal(corr,0)
    print('opposite similarity median/max',np.median(-corr.min(1)), -corr.min())
    sdc=np.linalg.svd(dc,compute_uv=False)
    print('DC rank energy 8/16/32',*[round((sdc[:r]**2).sum()/(sdc**2).sum(),3) for r in (8,16,32)])
print('\nHEAD')
for k in ['fc1_w','fc2_w']:
    a=w[k]; s=np.linalg.svd(a,compute_uv=False)
    print(k,'spectrum',np.round(s[:16],3))
print('fc1 row sums',np.round(w['fc1_w'].sum(1),2))
print('fc2',np.round(w['fc2_w'],2))
