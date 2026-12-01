# WHY: Examine signs, biases, and weight-space decompositions without computing any network activations.
import numpy as np
for n in ['conv1','conv2','conv3','conv4','conv5','conv6','fc1','fc2']:
    a=np.asarray(W['base_'+n+'_w'])
    b=np.asarray(W['base_'+n+'_b'])
    print(n,'weight norm',np.linalg.norm(a),'weight mean',a.mean(),'positive fraction',(a>0).mean())
    print(' bias quantiles',np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
for p in ['base','A','B']:
    c=np.asarray(W[p+'_conv6_w']).reshape(128,-1)
    b=np.asarray(W[p+'_conv6_b'])
    f=np.asarray(W[p+'_fc1_w'])
    print('\n',p,'conv6 bias',np.round(b,3))
    print('conv6 row sums quantiles',np.quantile(c.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print('fc1 row sums quantiles',np.quantile(f.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print('fc1 col sums quantiles',np.quantile(f.sum(0),[0,.1,.25,.5,.75,.9,1]))
    print('fc1 positive frac', (f>0).mean())
    print('conv6 strongest row indices',np.argsort(np.linalg.norm(c,axis=1))[-12:])
    print('fc2 col norms quantiles',np.quantile(np.linalg.norm(W[p+'_fc2_w'],axis=0),[0,.1,.25,.5,.75,.9,1]))
for n in ['conv6_w','fc1_w']:
    base=np.asarray(W['base_'+n]).reshape(128,-1)
    da=np.asarray(W['A_'+n]).reshape(128,-1)-base
    db=np.asarray(W['B_'+n]).reshape(128,-1)-base
    for name, m in [('dA',da),('dB',db),('A-B',da-db)]:
        s=np.linalg.svd(m,compute_uv=False)
        print(n,name,'singular first 20',np.round(s[:20],4),'tail',np.round(s[-8:],4))
        print('top energy fractions',np.cumsum(s*s)[[0,1,3,7,15,31,63,95]]/(s@s))
