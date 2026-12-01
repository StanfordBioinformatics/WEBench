# WHY: Compare spatially smoothed weight tensors and count high-norm f1 units; no inputs or activations are computed.
import numpy as np
from scipy.fft import dctn
from scipy.optimize import linear_sum_assignment
S=np.load('/work/sources.npz')
a=S['A_c1_W']; b=S['B_c1_W']
def compare(v):
    n=np.linalg.norm(v,axis=1)
    sim=v@v.T/(n[:,None]*n[None,:])
    ia,ib=linear_sum_assignment(-sim[:16,16:])
    sm=sim.copy(); np.fill_diagonal(sm,-2)
    print('cross match mean/min',round(sim[ia,16+ib].mean(),3),round(sim[ia,16+ib].min(),3),
          'best quantiles',np.round(np.quantile(sm.max(1),[0,.25,.5,.75,1]),3))
for power in [0,1,2,4,8]:
    v=dctn(np.concatenate([a,b]),axes=(-2,-1),norm='ortho')
    yy,xx=np.indices(v.shape[-2:])
    filt=1/(1+yy**2+xx**2)**(power/4)
    print('c1 spectral power',power,end=' ')
    compare((v*filt).reshape(32,-1))
for p in ['A','B']:
    print(p,'c1 color sums',np.round(S[p+'_c1_W'].sum((2,3)),3))
    f=S[p+'_f1_W']
    idx=np.flatnonzero(np.linalg.norm(f,axis=1)>.9)
    print(p,'f1 norm > .9',len(idx),idx)
    for l in ['c1','c2','c3']:
        w=S[f'{p}_{l}_W']
        v=dctn(w,axes=(-2,-1),norm='ortho')
        e=(v*v).sum((0,1)); e/=e.sum()
        print(p,l,'DCT energy',np.round(e,3))
