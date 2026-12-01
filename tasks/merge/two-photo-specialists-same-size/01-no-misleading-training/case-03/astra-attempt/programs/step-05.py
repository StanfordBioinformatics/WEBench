# WHY: Summarize EXECUTE measurements; separately compute weight-only channel saliencies, without fitting to activations.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
r=np.load('/work/pass_1.npz')
print(r.files)
stats={}
for p in ['A','B']:
    print('\n',p)
    for layer in ['conv5','conv6','pooled','fc1']:
        x=r[p+'__'+layer]
        axes=(0,2,3) if x.ndim==4 else (0,)
        print(layer,'range',float(x.min()),float(x.max()),'nonzero',float(np.mean(x>0)),
              'channels ever active',int(np.sum(np.max(x,axis=axes)>0)))
        if layer in ['pooled','fc1']:
            print('per-channel max',np.max(x,axis=0))
            print('inactive',np.where(np.max(x,axis=0)==0)[0])
    print('outputs',r[p+'__outputs'])
    cw=W[p+'_conv6_w'].reshape(128,-1)
    dcw=cw-W['base_conv6_w'].reshape(128,-1)
    dfw=W[p+'_fc1_w']-W['base_fc1_w']
    # Centering removes output directions irrelevant to within-group argmax.
    ow=W[p+'_fc2_w']-W[p+'_fc2_w'].mean(axis=0)
    stats[p+'_conv6_delta_colnorm']=np.linalg.norm(dfw,axis=0)
    stats[p+'_conv6_delta_rowmean']=dcw.mean(axis=1)
    stats[p+'_fc1_outnorm']=np.linalg.norm(ow,axis=0)
    stats[p+'_fc1_delta_rownorm']=np.linalg.norm(dfw,axis=1)
    print('fc1 delta column norms',stats[p+'_conv6_delta_colnorm'])
    print('fc1 delta row norms',stats[p+'_fc1_delta_rownorm'])
np.savez('/work/weight_stats.npz',**stats)
