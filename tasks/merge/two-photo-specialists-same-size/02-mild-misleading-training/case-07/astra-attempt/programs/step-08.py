# WHY: Identify possible regularizer-induced groups using only weight-update geometry.
import numpy as np
from scipy.cluster.vq import kmeans2
for p in ['A','B']:
    print('\nNETWORK',p)
    for n in ['conv6_w','fc1_w']:
        base=W['base_'+n].reshape(128,-1)
        cur=W[p+'_'+n].reshape(128,-1)
        d=cur-base
        u,s,v=np.linalg.svd(d,full_matrices=False)
        print(n,'leading left singular loadings sorted')
        print([(int(i),round(float(u[i,0]*s[0]),3)) for i in np.argsort(u[:,0])])
        mean_delta=d.mean(1)
        print('row mean delta sorted',[(int(i),round(float(mean_delta[i]),4)) for i in np.argsort(mean_delta)])
        # Principal coordinates are transformations of the weight tensors, not activations.
        z=u[:,:6]*s[:6]
        cen, lab=kmeans2(z,3,minit='++',seed=3,iter=60)
        for k in range(3):
            ix=np.flatnonzero(lab==k)
            print('cluster',k,'size',len(ix),'rows',ix.tolist(),
                  'mean delta',float(mean_delta[ix].mean()),
                  'center',np.round(cen[k],3))
    print('fc1 bias delta sorted',[(int(i),round(float((W[p+'_fc1_b']-W['base_fc1_b'])[i]),3))
                                  for i in np.argsort(W[p+'_fc1_b']-W['base_fc1_b'])])
