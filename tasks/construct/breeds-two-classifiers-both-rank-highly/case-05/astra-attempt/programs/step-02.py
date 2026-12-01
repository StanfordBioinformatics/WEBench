# WHY: Measure only weight-tensor structure: spatial energy, singular values, and class-head correlations.
import numpy as np
W=np.load('/work/source_weights.npz')
for name in ['t1_conv1_w','t1_conv2_w','t1_conv3_w','t1_conv4_w','t1_conv5_w','t1_conv6_w','t2_b1_w','t2_b2_w','t2_b3_w','t2_b4_w']:
    a=W[name]
    print('\n',name)
    e=(a*a).sum((0,1)); print('spatial energy fractions:\n',np.round(e/e.sum(),3))
    s=np.linalg.svd(a.reshape(len(a),-1),compute_uv=False)
    print('singular energy ranks',[(r,round(float((s[:r]**2).sum()/(s*s).sum()),3)) for r in [8,16,24,32,48] if r<=len(s)])
    a=a.reshape(len(a),-1); a/=np.linalg.norm(a,axis=1,keepdims=True)
    cs=a@a.T; np.fill_diagonal(cs,-1)
    print('nearest positive channel cosines quantiles',np.quantile(cs.max(1),[0,.25,.5,.75,1]))
for name in ['t1_fc2_w','t2_fc_w']:
    a=W[name].copy(); a-=a.mean(0)
    print('\n',name,'bias',np.round(W[name[:-1]+'b'],3))
    print('row norms',np.round(np.linalg.norm(a,axis=1),3))
    print('class cosines:\n',np.round(a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)),2))
    u,s,v=np.linalg.svd(a,full_matrices=False)
    print('singular',np.round(s,3))
    print('first 3 class axes:\n',np.round(u[:,:3]*s[:3],3))
print('T2 fc mean/max row norms',np.linalg.norm(W['t2_fc_w'][:,:96],axis=1),np.linalg.norm(W['t2_fc_w'][:,96:],axis=1))
