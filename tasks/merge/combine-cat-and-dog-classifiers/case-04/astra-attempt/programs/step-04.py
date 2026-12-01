# WHY: Inspect weight-only spatial structure and downstream salience to design channel compression.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
D=np.load('/work/sources.npz')
def cos(x):
    x=x.reshape(len(x),-1)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-15)
a=D['A_c1_W'];b=D['B_c1_W']
for s in (0, .5, 1, 1.5, 2):
    aa=gaussian_filter(a,(0,0,s,s)) if s else a
    bb=gaussian_filter(b,(0,0,s,s)) if s else b
    C=cos(aa)@cos(bb).T
    i,j=linear_sum_assignment(-C)
    Q=np.concatenate((cos(aa),cos(bb))); CC=Q@Q.T
    np.fill_diagonal(CC,-1)
    print('c1 spatial smoothing',s,'cross match',np.round(np.quantile(C[i,j],[0,.25,.5,.75,1]),3),
          'all nearest',np.round(np.quantile(CC.max(1),[0,.25,.5,.75,1]),3))
for p in ('A','B'):
    print('\n',p)
    for l,nxt in (('c1','c2'),('c2','c3'),('c3','c5'),('c5','fc'),('fc','head')):
        w=D[p+'_'+l+'_W']; out=D[p+'_'+nxt+'_W']
        if l=='fc': out=out-out.mean(0,keepdims=True)
        inn=np.linalg.norm(w.reshape(len(w),-1),axis=1)
        on=np.linalg.norm(np.moveaxis(out,1,0).reshape(out.shape[1],-1),axis=1)
        print(l, 'incoming norm',np.round(np.quantile(inn,[0,.1,.25,.5,.75,.9,1]),3),
              'outgoing norm',np.round(np.quantile(on,[0,.1,.25,.5,.75,.9,1]),3))
    f=D[p+'_fc_W'];h=D[p+'_head_W'];h=h-h.mean(0,keepdims=True)
    print('fc row: index, bias, row sum, incoming norm, centered outgoing norm')
    for i in range(64):
        print(i,*np.round([D[p+'_fc_b'][i], f[i].sum(),np.linalg.norm(f[i]),np.linalg.norm(h[:,i])],3))
