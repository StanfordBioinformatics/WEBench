# WHY: Compare raw and spatially weighted filter geometry, and inspect low-norm convolutional units.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load('/work/sources.npz')
a=np.concatenate([z['A_c1_W'],z['B_c1_W']]).reshape(32,-1)
coords=np.array([(r,c) for r in range(3) for c in range(5)])
d=np.sum((coords[:,None]-coords[None,:])**2,axis=2)
for length in [0,0.7,1.2,2.,4.]:
    sp=np.eye(15) if length==0 else np.exp(-d/(2*length**2))
    color=.25*np.eye(3)+.75*np.ones((3,3))
    cov=np.kron(color,sp)
    g=a@cov@a.T
    cos=g/np.sqrt(np.diag(g)[:,None]*np.diag(g)[None,:])
    i,j=linear_sum_assignment(-cos[:16,16:])
    cc=cos.copy(); np.fill_diagonal(cc,-2)
    print('length',length,'cross match mean',round(float(cos[i,j+16].mean()),3),
          'matched',np.round(cos[i,j+16],2),
          'union nearest',np.round(np.quantile(cc.max(1),[0,.25,.5,.75,1]),3),
          'weighted norms',np.round(np.sqrt(np.diag(g)),2))
for s in ['A','B']:
    print(s)
    for l in ['c2','c3']:
        w=z[f'{s}_{l}_W']
        norms=np.linalg.norm(w.reshape(len(w),-1),axis=1)
        ids=np.where(norms<.7)[0]
        print(l,'small units',ids,'row means',np.round(w[ids].mean((1,2,3)),4))
        nxt=z[f'{s}_'+('c3_W' if l=='c2' else 'f1_W')]
        if l=='c3': nxt=nxt.reshape(64,64,16)
        out=np.linalg.norm(np.moveaxis(nxt,1,0).reshape(len(w),-1),axis=1)
        print('out norms',np.round(out,3))
