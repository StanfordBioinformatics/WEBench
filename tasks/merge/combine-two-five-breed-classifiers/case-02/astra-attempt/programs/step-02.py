# WHY: Analyze tensor geometry only: channel similarities, spectra, signs, and downstream weight strength.
import numpy as np
from scipy.optimize import linear_sum_assignment
S=np.load('/work/sources.npz')
for l in ['c1','c2','c3','f1']:
    print('\nLAYER',l)
    for p in ['A','B']:
        w=S[f'{p}_{l}_W']; b=S[f'{p}_{l}_b']; v=w.reshape(w.shape[0],-1)
        n=np.linalg.norm(v,axis=1)
        sim=(v@v.T)/(n[:,None]*n[None,:])
        np.fill_diagonal(sim,-2)
        sv=np.linalg.svd(v,compute_uv=False)
        print(p,'best cosine quantiles',np.round(np.quantile(sim.max(1),[0,.25,.5,.75,1]),3),
              'sv',np.round(sv[:12],3))
        if l in ['c3','f1']:
            if l=='f1':
                out=np.linalg.norm(S[p+'_f2_W']-S[p+'_f2_W'].mean(0),axis=0)
            else:
                out=np.linalg.norm(S[p+'_f1_W'].reshape(64,64,16),axis=(0,2))
            stats=np.array([np.arange(len(b)),n,b,v.mean(1), (v>0).mean(1),out]).T
            print(p, 'index,norm,bias,mean,positive fraction,outnorm')
            print(np.round(stats,4))
    if l=='c1':
        a=S['A_c1_W'].reshape(16,-1); b=S['B_c1_W'].reshape(16,-1)
        sim=a@b.T/np.linalg.norm(a,axis=1)[:,None]/np.linalg.norm(b,axis=1)[None,:]
        i,j=linear_sum_assignment(-sim)
        print('cross-source matched cosines',np.round(sim[i,j],3))
        print('cross-source max cosines',np.round(sim.max(1),3))
