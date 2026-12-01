# WHY: Examine channel redundancy, downstream weight importance, and exact nonnegative-input dead-unit conditions.
import numpy as np
from scipy.optimize import linear_sum_assignment
S=np.load('/work/sources.npz')
for p in ('A','B'):
    print('\nSOURCE',p)
    for l in ('c1','c2','c3','c4','c5','fc'):
        w=S[p+'_'+l+'_W']; b=S[p+'_'+l+'_b']
        f=w.reshape(w.shape[0],-1)
        n=np.linalg.norm(f,axis=1)
        cos=f@f.T/np.maximum(n[:,None]*n[None,:],1e-30)
        np.fill_diagonal(cos,-2)
        print(l, "norm quantiles",np.round(np.quantile(n,[0,.1,.25,.5,.75,.9,1]),3),
              "nearest cosine",np.round(np.quantile(cos.max(1),[0,.25,.5,.75,1]),3),
              "all-nonpos",np.flatnonzero((f.max(1)<=0)&(b<=0)).tolist())
    w=S[p+'_c4_W'].reshape(128,7); b=S[p+'_c4_b']
    print("c4 (index, positive tap sum, negative tap sum, bias, c5 input norm, fc input norm):")
    ni=np.linalg.norm(S[p+'_c5_W'],axis=(0,2,3)); nf=np.linalg.norm(S[p+'_fc_W'],axis=0)
    ix=np.argsort(w.clip(0).sum(1)+b.clip(0))
    print(np.round(np.stack([ix,w[ix].clip(0).sum(1),w[ix].clip(None,0).sum(1),b[ix],ni[ix],nf[ix]],1),3))
    f=S[p+'_fc_W'];h=S[p+'_head_W']
    print("fc row sums",np.round(np.sort(f.sum(1)),2))
    print("head column centered norms",np.round(np.sort(np.linalg.norm(h-h.mean(0),axis=0)),3))
a=S['A_c1_W'].reshape(48,-1);b=S['B_c1_W'].reshape(48,-1)
cos=a@b.T/np.linalg.norm(a,axis=1)[:,None]/np.linalg.norm(b,axis=1)[None,:]
r,c=linear_sum_assignment(-cos)
print("\nc1 between-source matched cosine",np.round(np.quantile(cos[r,c],[0,.1,.25,.5,.75,.9,1]),3))
print("c1 best cosine",np.round(np.quantile(cos.max(1),[0,.1,.25,.5,.75,.9,1]),3))
