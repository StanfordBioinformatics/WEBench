# WHY: Compare output-weight shifts across head-weight directions; these are tensor statistics, not activations.
import numpy as np
from scipy.stats import spearmanr
z=np.load('/work/weights_copy.npz')
V=z['fc2_w']; F=z['fc1_w']; b=z['fc1_b']
stats={
    'fc1_mean':F.mean(axis=1),
    'fc1_norm':np.linalg.norm(F,axis=1),
    'fc1_bias':b,
    'fc2_col_mean':V.mean(axis=0),
    'fc2_col_std':V.std(axis=0),
}
print('Output-row quantiles:')
print(np.round(np.quantile(V,[0.05,0.1,0.25,0.5,0.75,0.9,0.95],axis=1).T,5))
print('Correlations between column summaries:')
for name,a in stats.items():
    print(name, {name2:round(float(np.corrcoef(a,a2)[0,1]),3) for name2,a2 in stats.items()})
for name in ['fc1_mean','fc1_norm','fc1_bias','fc2_col_std']:
    inds=np.argsort(stats[name])
    print('\nQuartile column means grouped by',name)
    print(np.round(np.stack([V[:,idx].mean(axis=1) for idx in np.array_split(inds,4)],axis=1),5))
print('\nFC1 column/row means quantiles:',np.quantile(F.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
print('FC1 norms quantiles:',np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print('Output row correlation')
print(np.round(np.corrcoef(V),3))
print('Centered output singular values',np.linalg.svd(V-V.mean(axis=0),compute_uv=False))
