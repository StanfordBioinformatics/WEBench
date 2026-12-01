# WHY: Measure weight-only redundancy, signs and proximity to initialization scales to guide an analytic compression design.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load('/work/sources.npz')
for p in ['A','B']:
    print('\nSOURCE',p)
    for l in ['c1','c2','c3','c5','fc']:
        w=z[p+'_'+l+'_W']; b=z[p+'_'+l+'_b']
        f=w.reshape(len(w),-1); bound=1/np.sqrt(f.shape[1])
        mx=np.max(np.abs(f),axis=1)
        print(l, "init_bound",round(bound,5),
              "max quantiles",np.round(np.quantile(mx,[0,.1,.25,.5,.75,.9,1]),4),
              "within_init",int(np.sum(mx<bound*1.005)),
              "rowmean q",np.round(np.quantile(f.mean(1),[0,.25,.5,.75,1]),4),
              "effective_rank", round(float(np.linalg.norm(np.linalg.svd(f,compute_uv=False),1)**2/np.linalg.norm(f)**2),2))
    w=z[p+'_c4_W'][:,0,:,0]; b=z[p+'_c4_b']
    print("c4 all-nonpos", np.where(np.max(w,axis=1)<=0)[0])
    print("c4 b and kernel sums, and c3 max per row")
    print(np.round(np.stack([b,w.sum(1),np.max(w,1),np.max(np.abs(z[p+'_c3_W']),axis=(1,2,3))],axis=1),3))
a=z['A_c1_W'].reshape(48,-1); b=z['B_c1_W'].reshape(48,-1)
cos=a@b.T/np.linalg.norm(a,axis=1)[:,None]/np.linalg.norm(b,axis=1)[None,:]
i,j=linear_sum_assignment(-cos)
print("c1 matched cosine",np.round(np.quantile(cos[i,j],[0,.1,.25,.5,.75,.9,1]),3))
