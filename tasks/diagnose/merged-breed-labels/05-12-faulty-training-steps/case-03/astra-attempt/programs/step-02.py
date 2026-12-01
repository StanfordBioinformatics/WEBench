# WHY: Compare output-weight rows using weight-only coordinate summaries to assess
# whether the apparent merged-label shifts are broad rather than isolated.
import numpy as np
a=np.asarray(W['fc2_w']); b=np.asarray(W['fc1_w']); bias=np.asarray(W['fc1_b'])
s=b.sum(1); n=np.linalg.norm(b,axis=1); cs=a.std(0)
print('fc1 row-sum quantiles:', np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print('fc2 column-std quantiles:', np.quantile(cs,[0,.1,.25,.5,.75,.9,1]))
print('Row means on subsets; columns are output units 0..11')
for desc, mask in [
    ('all',np.ones(128,dtype=bool)),
    ('fc1 row sum > 0',s>0),
    ('fc1 row sum > median',s>np.median(s)),
    ('fc1 row sum > q75',s>np.quantile(s,.75)),
    ('fc1 row sum <= 0',s<=0),
    ('fc2 col std > median',cs>np.median(cs)),
    ('fc2 col std > q75',cs>np.quantile(cs,.75)),
    ('fc2 col std <= median',cs<=np.median(cs)),
]:
    print(desc,mask.sum(),np.round(a[:,mask].mean(1),5))
print('Row quantiles [q05,q10,q20,q25,q50,q75,q80,q90,q95]')
print(np.round(np.quantile(a,[.05,.1,.2,.25,.5,.75,.8,.9,.95],axis=1).T,5))
print('fc2 pairwise cosine')
print(np.round(a@a.T/np.linalg.norm(a,axis=1)[:,None]/np.linalg.norm(a,axis=1)[None,:],3))
print('Hidden coordinates: index, fc1_sum, bias, norm, fc2_mean, fc2_std')
for j in np.argsort(s):
    print(j,*np.round([s[j],bias[j],n[j],a[:,j].mean(),cs[j]],5))
