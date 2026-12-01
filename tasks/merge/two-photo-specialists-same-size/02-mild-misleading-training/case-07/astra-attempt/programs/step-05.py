# WHY: Summarize EXECUTE diagnostics, then independently inspect channel importance from weights.
import numpy as np
D=np.load('/work/pass_1.npz')
print(D.files)
for p in ['A','B']:
    print('\nNETWORK',p)
    for n in ['conv5','conv6','pooled','fc1']:
        a=D[p+'__'+n]
        axes=tuple(i for i in range(a.ndim) if i!=1)
        mx=a.max(axis=axes)
        mean=a.mean(axis=axes)
        nz=(a>0).mean(axis=axes)
        print(n,'global min,max,mean',a.min(),a.max(),a.mean(),
              'active channels',int((mx>0).sum()),'positive fraction',float((a>0).mean()))
        if n in ['conv6','fc1']:
            print('top mean channels',[(int(i),round(float(mean[i]),4),round(float(nz[i]),3)) for i in np.argsort(mean)[-32:][::-1]])
            print('mean quantiles',np.quantile(mean,[0,.1,.25,.5,.75,.9,1]))
            print('per input active',[(int(np.sum(np.max(ai,axis=tuple(range(1,ai.ndim)))>0)) if ai.ndim>1 else int((ai>0).sum())) for ai in a])
    c=np.asarray(W[p+'_conv6_w']).reshape(128,-1)
    f=np.asarray(W[p+'_fc1_w'])
    o=np.asarray(W[p+'_fc2_w'])
    o=o-o.mean(0,keepdims=True)
    print('conv6 weights positive fraction quantiles',np.quantile((c>0).mean(1),[0,.25,.5,.75,1]))
    print('conv6 weight delta per row',np.round(np.linalg.norm(c-W['base_conv6_w'].reshape(128,-1),axis=1),2))
    print('fc1 outgoing centered norm quantiles',np.quantile(np.linalg.norm(o,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print('fc1 outgoing centered largest',np.argsort(np.linalg.norm(o,axis=0))[-32:][::-1])
