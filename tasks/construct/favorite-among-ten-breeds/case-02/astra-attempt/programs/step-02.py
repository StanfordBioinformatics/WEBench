# WHY: Measure only weight structure: spatial concentration, kernel correlations, channel redundancy, and subset-head directions.
import numpy as np
z=np.load('/work/source_weights.npz')
for i in range(1,7):
    w=z[f'conv{i}_w']; b=z[f'conv{i}_b']
    e=np.sum(w*w,axis=(0,1)); s=w.sum(axis=(2,3))
    print('\nLAYER',i,'spatial energy fractions:\n',np.round(e/e.sum(),3))
    print('DC energy / independent-offset energy',np.linalg.norm(s)**2/np.linalg.norm(w)**2)
    a=w.reshape(w.shape[0],-1)
    n=np.linalg.norm(a,axis=1)
    corr=(a@a.T)/np.outer(n,n)
    np.fill_diagonal(corr,-2)
    print('nearest positive row cosine',np.round(np.percentile(corr.max(1),[0,25,50,75,100]),3))
    print('row norm quantiles',np.round(np.percentile(n,[0,25,50,75,100]),3))
    print('bias quantiles',np.round(np.percentile(b,[0,25,50,75,100]),3))
    print('row-sum quantiles',np.round(np.percentile(s.sum(1),[0,25,50,75,100]),3))
    if i in [1,2]:
        print('bias',np.round(b,3))
        print('norm',np.round(n,3))
s=z['subset'].astype(int)
fc2=z['fc2_w'][s]; fc2-=fc2.mean(0)
print('\nsubset centered fc2 singular values',np.linalg.svd(fc2,compute_uv=False))
print('head bias',z['fc2_b'][s])
print('attn q',np.round(z['attn_q'],3))
np.save('/work/subset_head.npy',fc2)
