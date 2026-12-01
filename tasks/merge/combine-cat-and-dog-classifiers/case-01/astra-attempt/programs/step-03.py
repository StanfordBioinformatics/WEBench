# WHY: Compare weight-space clustering quality, including spatial smoothing and downstream column directions; no inputs or activations are used.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load('/work/sources.npz')
def cosstats(x):
    x=x.reshape(len(x),-1)
    n=np.linalg.norm(x,axis=1)
    c=x@x.T/np.maximum(n[:,None]*n[None,:],1e-30)
    np.fill_diagonal(c,-np.inf)
    return np.round(np.quantile(c.max(1),[0,.1,.25,.5,.75,.9,1]),3)
for sig in [0,.6,1.,1.5]:
    f=np.concatenate([z['A_c1_W'],z['B_c1_W']])
    if sig: f=gaussian_filter(f,(0,0,sig,sig))
    print("c1 union smoothing",sig,"best cosine",cosstats(f))
for p in ['A','B']:
    print(p)
    for l in ['c2','c3','c5','fc']:
        w=z[p+'_'+l+'_W']
        print(l,"raw cosine",cosstats(w))
        if w.ndim==4:
            sm=gaussian_filter(w, (0,0,.8,.8))
            print(l,"smooth cosine",cosstats(sm))
        print(l,"norm q",np.round(np.quantile(np.linalg.norm(w.reshape(len(w),-1),axis=1),[0,.25,.5,.75,1]),3))
    c3=z[p+'_c3_W']; c4=z[p+'_c4_W']; c5=z[p+'_c5_W']; fc=z[p+'_fc_W']; head=z[p+'_head_W']
    print("fc outgoing col similarity",cosstats((head-head.mean(0)).T))
    print("fc weight mean versus head norm:")
    print(np.round(np.stack([fc.mean(1), np.linalg.norm(fc,axis=1), np.linalg.norm(head-head.mean(0),axis=0)],1),3))
