# WHY: Identify separable weight-update populations and possible compression supports using weight-only norms.
import numpy as np
for p in ['A','B']:
    d=W[p+'_fc1_w']-W['base_fc1_w']
    print('\n',p)
    for desc,n in [('fc1 row update',np.linalg.norm(d,axis=1)),
                   ('fc1 column update',np.linalg.norm(d,axis=0)),
                   ('fc1 row norm',np.linalg.norm(W[p+'_fc1_w'],axis=1)),
                   ('fc1 column norm',np.linalg.norm(W[p+'_fc1_w'],axis=0))]:
        order=np.argsort(n)
        print(desc)
        print('sorted:',np.round(n[order],4))
        for k in [24,32,40,48,56,60,64,72]:
            print('top',k,'cut',n[order[-k]],'next',n[order[-k-1]])
    n=np.linalg.norm(d,axis=1)
    print('fc1 >.5 count and indices',sum(n>.5),np.where(n>.5)[0].tolist())
    n=np.linalg.norm(d,axis=0)
    print('largest 40 fc1 column updates',sorted(np.argsort(n)[-40:].tolist()))
    # Relative output influence of low- and high-adaptation units.
    for subset in [np.argsort(np.linalg.norm(d,axis=1))[:64],
                   np.argsort(np.linalg.norm(d,axis=1))[64:]]:
        o=W[p+'_fc2_w'][:,subset]
        print('fc2 on row-update half: mean/norm centered',
              np.linalg.norm(o.mean(0)),np.linalg.norm(o-o.mean(0)))
