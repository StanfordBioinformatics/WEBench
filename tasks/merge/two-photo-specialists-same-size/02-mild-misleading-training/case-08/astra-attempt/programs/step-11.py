# WHY: Analyze source weight submatrices selected by update norms, without using activation values to select weights.
import numpy as np
for p in ['A','B']:
    f=W[p+'_fc1_w']; d=f-W['base_fc1_w']
    H=np.argsort(np.linalg.norm(d,axis=1))[-60:]
    print('\n',p)
    for desc,n in [
        ('core outgoing weight norm',np.linalg.norm(f[H],axis=0)),
        ('core outgoing update norm',np.linalg.norm(d[H],axis=0)),
        ('core outgoing positive norm',np.linalg.norm(np.maximum(f[H],0),axis=0)),
        ('core outgoing signed sum',f[H].sum(0))
    ]:
        idx=np.argsort(n)
        print(desc,'sorted',np.round(n[idx],3))
        print('top40',sorted(idx[-40:].tolist()))
    # Alignment of each conv6 update with its own source filter.
    c=W[p+'_conv6_w'].reshape(128,-1)
    dc=c-W['base_conv6_w'].reshape(128,-1)
    coeff=np.sum(c*dc,axis=1)/(np.linalg.norm(c,axis=1)*np.linalg.norm(dc,axis=1))
    print('conv6 update/filter cos quantiles',np.quantile(coeff,[0,.1,.25,.5,.75,.9,1]))
