# WHY: Complete the interrupted weight-salience diagnostic using explicit sums of squares.
import numpy as np
z=np.load('/work/sources.npz')
for p in ['A','B']:
    print('\n',p)
    for prev,nextl in [('c1','c2'),('c2','c3'),('c4','c5'),('c5','fc'),('fc','head')]:
        w=z[p+'_'+nextl+'_W']
        c=np.moveaxis(w,1,0).reshape(w.shape[1],-1)
        print(prev,'outgoing norm',np.round(np.quantile(np.linalg.norm(c,axis=1),[0,.1,.25,.5,.75,.9,1]),3))
    c3=z[p+'_c3_W']; c5=z[p+'_c5_W']; fc=z[p+'_fc_W']
    q=np.stack([np.sqrt(np.sum(c5**2,axis=(0,2,3))),
                np.sqrt(np.sum(c5**2,axis=(1,2,3))),
                np.linalg.norm(fc,axis=0),
                c3.mean((1,2,3)),
                c5.mean((1,2,3))],1)
    order=np.argsort(q[:,0])[::-1]
    print('h index / c5 column norm / c5 row norm / fc column norm / c3 mean / c5 mean')
    for i in order: print(i,*np.round(q[i],3))
