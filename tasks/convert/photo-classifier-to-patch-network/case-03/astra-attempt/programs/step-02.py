# WHY: Analyze spatial and channel structure of weights, including the grouped residual operator.
import numpy as np
from scipy.special import ndtr
w=np.load('/work/source_weights.npz')
for i in range(1,7):
    a=w[f'conv{i}_w']; b=w[f'conv{i}_b']
    dc=a.sum(axis=(-1,-2))
    centered=a-a.mean(axis=(-1,-2),keepdims=True)
    norms=np.linalg.norm(a.reshape(len(a),-1),axis=1)
    s=np.linalg.svd(dc,compute_uv=False)
    print("\nCONV",i, "DC singular values",np.round(s[:12],3))
    print("spatial DC energy fraction",np.sum(a.mean(axis=(-1,-2),keepdims=True)**2)*a.shape[-1]*a.shape[-2]/np.sum(a*a))
    print("norm min/median/max",np.round(np.quantile(norms,[0,.5,1]),3),
          "bias/norm quantiles",np.round(np.quantile(b/norms,[0,.1,.25,.5,.75,.9,1]),3))
    print("spatial energy\n",np.round(np.sum(a*a,axis=(0,1))/np.sum(a*a),3))
    print("DC rows: row-sum quantiles",np.round(np.quantile(dc.sum(axis=1),[0,.25,.5,.75,1]),3))
a=w['conv1_w']
print("\nCONV1 channel sums and norm per filter")
for i in range(32):
    print(i,np.round(a[i].sum(axis=(1,2)),3),round(float(np.linalg.norm(a[i])),3),round(float(w['conv1_b'][i]),3))
print("attention norm, sum",np.linalg.norm(w['attn_q']),w['attn_q'].sum())
print("fc2 row sums",w['fc2_w'].sum(axis=1))
print("fc2 bias",w['fc2_b'])
