# WHY: Measure weight-space redundancy, not activations, to choose a compression design.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load('/work/sources.npz')
for s in ['A','B']:
    print('\n',s)
    for l in ['c1','c2','c3','f1']:
        a=z[f'{s}_{l}_W'].reshape(z[f'{s}_{l}_W'].shape[0],-1)
        b=z[f'{s}_{l}_b']
        n=np.linalg.norm(a,axis=1)
        cos=(a@a.T)/(n[:,None]*n[None,:])
        np.fill_diagonal(cos,-2)
        sv=np.linalg.svd(a,compute_uv=False)
        print(l,'max cosine quantiles',np.round(np.quantile(cos.max(1),[0,.25,.5,.75,1]),3),
              'rank half energy',round(float(np.sum(sv[:len(sv)//2]**2)/np.sum(sv**2)),3),
              'row mean range',np.round(np.quantile(a.mean(1),[0,.25,.5,.75,1]),4))
        if l=='f1':
            active=np.where(n>.8)[0]
            print('large-norm f1',len(active),active.tolist())
            print('head column norms',np.round(np.linalg.norm(z[s+'_f2_W']-z[s+'_f2_W'].mean(0),axis=0),3))
a=z['A_c1_W'].reshape(16,-1)
b=z['B_c1_W'].reshape(16,-1)
cos=a@b.T/np.linalg.norm(a,axis=1)[:,None]/np.linalg.norm(b,axis=1)[None,:]
i,j=linear_sum_assignment(-cos)
print('\nc1 cross-source matching',list(zip(i.tolist(),j.tolist(),np.round(cos[i,j],3).tolist())))
print('c1 low-frequency color sums:')
for s in ['A','B']:
    print(s,np.round(z[s+'_c1_W'].sum((2,3)),2))
