# WHY: Identify structural unit classes and exact/near duplicate incoming parameter rows using weights only.
import numpy as np
for p in ['A','B']:
    d=dict(np.load('/work/source_'+p+'.npz'))
    wi=d['W_ih'].reshape(3,64,8); wh=d['W_hh'].reshape(3,64,64)
    bi=d['b_ih'].reshape(3,64); bh=d['b_hh'].reshape(3,64)
    print('\n',p)
    print('unit: input norms(r,z,n); recurrent norms(r,z,n); biases(ih r,z,n; hh r,z,n); Vnorm')
    for i in range(64):
        print(i, np.round(np.linalg.norm(wi[:,i],axis=1),3),
              np.round(np.linalg.norm(wh[:,i],axis=1),3),
              np.round(np.r_[bi[:,i],bh[:,i]],3),round(np.linalg.norm(d['V'][:,i]),3))
    for g in range(3):
        print('gate',g,'nonzero rows/cols',np.count_nonzero(wh[g],axis=1),np.count_nonzero(wh[g],axis=0))
    feat=np.concatenate([wi.transpose(1,0,2).reshape(64,-1),bi.T,bh.T],axis=1)
    dist=np.linalg.norm(feat[:,None]-feat[None,:],axis=2)
    np.fill_diagonal(dist,np.inf)
    print('nearest incoming row distances',np.round(np.min(dist,axis=1),6))
    print('nearest row IDs',np.argmin(dist,axis=1))
