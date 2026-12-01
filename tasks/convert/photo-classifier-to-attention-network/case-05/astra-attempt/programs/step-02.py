# WHY: Measure spatial/channel structure and filter alignment using only weight tensors.
import numpy as np
W=np.load('/work/source_weights.npz')
for l in range(1,7):
    w=W[f'conv{l}_w']
    d=w.sum(axis=(2,3))
    ss=np.linalg.svd(d,compute_uv=False)
    sp=w.transpose(2,3,0,1).reshape(-1,w.shape[0]*w.shape[1])
    u,s,v=np.linalg.svd(sp,full_matrices=False)
    print('\nconv',l,'DC rms',np.sqrt(np.mean(d*d)),'DC singular',np.round(ss[:12],3))
    print('Spatial energy',np.round(np.cumsum(s*s)/np.sum(s*s),3))
    print('Spatial basis',np.round(u[:,:min(3,len(s))].T.reshape(-1,*w.shape[2:]),3))
    print('row sum quantiles',np.round(np.quantile(d.sum(1),[0,.1,.25,.5,.75,.9,1]),3))
    print('positive weight mass',round(float(np.sum(np.maximum(w,0))/np.sum(abs(w))),3))
    if l==1:
        v=w.reshape(32,-1)
        corr=v@v.T/np.sqrt(np.outer(np.sum(v*v,1),np.sum(v*v,1)))
        np.fill_diagonal(corr,0)
        print('most negative filter cosines',np.round(corr.min(1),3))
        print('DC colors',np.round(d,2))
for name in ['fc1','fc2']:
    a=W[name+'_w']
    print(name,'row sums',np.round(a.sum(1),2))
print('q sum',W['attn_q'].sum(),'norm',np.linalg.norm(W['attn_q']))
