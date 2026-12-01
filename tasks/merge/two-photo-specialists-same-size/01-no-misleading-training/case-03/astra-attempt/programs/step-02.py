# WHY: Compare weight-only differences, singular spectra, and row structure to identify an analytic merge mechanism.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
for name in ['conv6_w','conv6_b','fc1_w','fc1_b','fc2_w','fc2_b']:
    a, b = W['A_'+name], W['B_'+name]
    print('\n', name)
    print('A-B norm', np.linalg.norm(a-b), 'cos', np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    if name not in ['fc2_w','fc2_b']:
        base = W['base_'+name]
        da, db = a-base, b-base
        print('delta norms', np.linalg.norm(da), np.linalg.norm(db), 'delta cos', np.vdot(da,db)/(np.linalg.norm(da)*np.linalg.norm(db)))
    if a.ndim > 1:
        for prefix in ['base','A','B']:
            mat = W[prefix+'_'+name].reshape(W[prefix+'_'+name].shape[0],-1)
            s = np.linalg.svd(mat, compute_uv=False)
            print(prefix, 'svals', s[:12], 'tail', s[-8:],
                  'row norm quantiles', np.quantile(np.linalg.norm(mat,axis=1), [0,.1,.25,.5,.75,.9,1]),
                  'positive fraction', np.mean(mat>0))
        if name != 'fc2_w':
            for label, m in [('A-base', da),('B-base', db),('A-B',a-b)]:
                s = np.linalg.svd(m.reshape(m.shape[0],-1),compute_uv=False)
                print(label, 'svals',s[:15],'tail',s[-5:],'energy ranks',
                      [(r,round(float(np.sum(s[:r]**2)/np.sum(s**2)),4)) for r in [1,2,4,8,16,32,64]])
for name in ['conv6_w','fc1_w']:
    for prefix in ['base','A','B']:
        m = W[prefix+'_'+name].reshape(128,-1)
        print(prefix,name,'row mean',np.quantile(np.mean(m,axis=1),[0,.1,.5,.9,1]),
              'row positive counts',np.quantile(np.sum(m>0,axis=1),[0,.1,.5,.9,1]))
for prefix in ['base','A','B']:
    for name in ['conv6_b','fc1_b']:
        print(prefix,name, 'quantiles', np.quantile(W[prefix+'_'+name],[0,.1,.25,.5,.75,.9,1]))
