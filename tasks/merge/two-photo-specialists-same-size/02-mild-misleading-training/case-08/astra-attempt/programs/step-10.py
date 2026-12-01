# WHY: Compute weight-only relevance diagnostics; all products and decompositions are between source weight tensors.
import numpy as np
for p in ['A','B']:
    d=W[p+'_fc1_w']-W['base_fc1_w']
    u,s,v=np.linalg.svd(d,full_matrices=False)
    o=W[p+'_fc2_w']; o=o-o.mean(0)
    # Projection onto the output head's row space in unit coordinates.
    q=np.linalg.svd(o,full_matrices=False)[2][:7].T
    class_update=q@(q.T@d)
    print('\n',p)
    for desc,n in [
        ('fc1 update top7 row energy',np.linalg.norm(u[:,:7]*s[:7],axis=1)),
        ('fc1 output norm',np.linalg.norm(o,axis=0)),
        ('conv6 outgoing class-update norm',np.linalg.norm(class_update,axis=0)),
        ('conv6 outgoing top7-update norm',np.linalg.norm(s[:7,None]*v[:7],axis=0))
    ]:
        idx=np.argsort(n)
        print(desc,'sorted',np.round(n[idx],3))
        print('top64 indices',sorted(idx[-64:].tolist()))
        if desc.startswith('fc1 update'):
            print('bottom64 indices',sorted(idx[:64].tolist()))
    # Bias adaptation is an independent weight diagnostic.
    print('fc1 bias delta sorted',np.round(np.sort(np.abs(W[p+'_fc1_b']-W['base_fc1_b'])),4))
