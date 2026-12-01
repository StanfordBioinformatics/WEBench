# WHY: Inspect weight-defined sign structure and redundancy; summarize probes only as diagnostics.
import numpy as np
D=np.load('/work/pass_1.npz')
for p in ['A','B']:
    c=W[p+'_conv6_w'].reshape(128,-1)
    f=W[p+'_fc1_w']
    dc=c-W['base_conv6_w'].reshape(128,-1)
    u,s,v=np.linalg.svd(dc,full_matrices=False)
    residual=dc-np.outer(u[:,0]*s[0],v[0])
    print('\n',p)
    print('top departure from common update',np.argsort(np.linalg.norm(residual,axis=1))[-48:][::-1].tolist())
    # Independent weight heuristic: response to a nonnegative, isotropic feature cone.
    score=c.mean(1)/np.linalg.norm(c,axis=1)*np.sqrt(c.shape[1])
    inds=np.argsort(score)[-32:][::-1]
    print('most positive normalized sums',[(int(i),round(float(score[i]),3)) for i in inds])
    print('fc1 weights on these first 8 columns: quantiles per column')
    for i in inds[:8]:
        print(int(i),np.round(np.quantile(f[:,i],[0,.1,.25,.5,.75,.9,1]),3))
    for j in range(8):
        g=D[p+'__pooled'][j]
        h=D[p+'__fc1'][j]
        print('probe',j,'g norm/sum',round(float(np.linalg.norm(g)),2),round(float(g.sum()),2),
              'g>0.1',int((g>.1).sum()),'h>0',int((h>0).sum()),
              'largest g',np.argsort(g)[-12:][::-1].tolist())
    # Incoming/outgoing energy of each fc1 row is independent of diagnostic inputs.
    print('fc1 negative/positive mass ratio quantiles',
          np.quantile(np.maximum(-f,0).sum(1)/(np.maximum(f,0).sum(1)+1e-12),[0,.1,.25,.5,.75,.9,1]))
