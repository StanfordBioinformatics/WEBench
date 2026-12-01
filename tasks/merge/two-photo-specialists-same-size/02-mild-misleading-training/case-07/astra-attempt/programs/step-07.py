# WHY: Compute products, norms, and decompositions of weights only to guide an algebraic merge.
import numpy as np
for p,core in [('A',[34,99,126]),('B',[12,53])]:
    f=W[p+'_fc1_w']; o=W[p+'_fc2_w']; o=o-o.mean(0,keepdims=True)
    c=W[p+'_conv6_w'].reshape(128,-1); b=W[p+'_conv6_b']
    eff=o@f
    print('\n',p,'core columns',core)
    for j in core:
        print(j,'fc1 column quantiles',np.quantile(f[:,j],[0,.1,.25,.5,.75,.9,1]),
              'positive rows',(f[:,j]>0).sum())
    print('all core positive',np.flatnonzero((f[:,core]>0).all(1)).tolist())
    print('all core negative',np.flatnonzero((f[:,core]<0).all(1)).tolist())
    print('core SVD',np.linalg.svd(f[:,core],compute_uv=False))
    print('core weights and outgoing norms')
    for i in range(128):
        if i%16==0: print('row, core weights, outgoing norm')
        print(i,np.round(f[i,core],3).tolist(),round(float(np.linalg.norm(o[:,i])),3))
    inds=np.argsort(np.linalg.norm(eff,axis=0))[-40:][::-1]
    print('effective fc2*fc1 col norms',[(int(i),round(float(np.linalg.norm(eff[:,i])),3)) for i in inds])
    dc=c-W['base_conv6_w'].reshape(128,-1)
    u,s,v=np.linalg.svd(dc,full_matrices=False)
    r=np.linalg.norm(dc-np.outer(u[:,0]*s[0],v[0]),axis=1)
    print('residual row norm quantiles',np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
