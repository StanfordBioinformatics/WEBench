# WHY: Analyze signs and downstream weight norms to assess whether structural pruning can pack the two specialists.
import numpy as np
for p in ['A','B']:
    c=W[p+'_conv6_w'].reshape(128,-1)
    f=W[p+'_fc1_w']
    out=W[p+'_fc2_w']; out=out-out.mean(0)
    print('\n',p)
    print('conv6 row sum quantiles',np.quantile(c.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print('conv6 negative fraction quantiles',np.quantile((c<0).mean(1),[0,.1,.25,.5,.75,.9,1]))
    print('fc1 row sum quantiles',np.quantile(f.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print('fc1 negative fraction quantiles',np.quantile((f<0).mean(1),[0,.1,.25,.5,.75,.9,1]))
    print('fc2 centered column norms quantiles',np.quantile(np.linalg.norm(out,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print('index conv6sum conv6bias fc1colnorm fc1rowsum fc1bias fc2colnorm')
    for i in range(128):
        print(i, *(round(float(z),4) for z in [c[i].sum(),W[p+'_conv6_b'][i],np.linalg.norm(f[:,i]),f[i].sum(),W[p+'_fc1_b'][i],np.linalg.norm(out[:,i])]))
