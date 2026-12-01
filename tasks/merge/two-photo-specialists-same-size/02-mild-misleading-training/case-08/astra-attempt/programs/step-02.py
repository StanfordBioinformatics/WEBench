# WHY: Examine weight-only structure, including frozen layers, bias patterns, and specialist update ranks.
import numpy as np
for k in range(1,7):
    a=W[f'base_conv{k}_w']; b=W[f'base_conv{k}_b']
    print('base conv',k,'w norm',np.linalg.norm(a),'bias quantiles',np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
    if k<=5:
        x=a.reshape(len(b),-1)
        print(' row norms',np.quantile(np.linalg.norm(x,axis=1),[0,.25,.5,.75,1]))
print('attn',np.linalg.norm(W['base_attn_q']))
for p in ['base','A','B']:
    b=W[p+'_conv6_b']
    print(p,'conv6 biases',np.round(b,3))
    for name in ['conv6_w','fc1_w']:
        if p=='base': continue
        d=(W[p+'_'+name]-W['base_'+name]).reshape(128,-1)
        s=np.linalg.svd(d,compute_uv=False)
        print(p,name,'delta singulars',np.round(s[::4],5))
for name in ['conv6_w','fc1_w']:
    a=W['A_'+name].reshape(128,-1); b=W['B_'+name].reshape(128,-1)
    c=np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    print(name,'same-row A/B cos',np.quantile(c,[0,.1,.25,.5,.75,.9,1]))
for p in ['base','A','B']:
    a=W[p+'_conv6_w'][:,:,:,0]
    print(p,'conv6 spatial mean norm by position',np.linalg.norm(a.sum(1),axis=0))
    print(p,'fc1 column sum quantiles',np.quantile(W[p+'_fc1_w'].sum(0),[0,.25,.5,.75,1]))
