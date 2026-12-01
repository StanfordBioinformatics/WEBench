# WHY: Analyze smoothed weight geometry and initialization fingerprints, without evaluating any network.
import numpy as np, importlib.util
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
S=np.load('/work/sources.npz')
for sigma in (0,.5,1,1.5,2):
    rows=[]
    for p in ('A','B'):
        w=S[p+'_c1_W']
        if sigma: w=gaussian_filter(w,(0,0,sigma,sigma),mode='reflect')
        rows.append(w.reshape(48,-1))
    a,b=rows
    cos=a@b.T/np.linalg.norm(a,axis=1)[:,None]/np.linalg.norm(b,axis=1)[None,:]
    r,c=linear_sum_assignment(-cos)
    print("smoothing",sigma,"matched cosine",np.round(np.quantile(cos[r,c],[0,.25,.5,.75,1]),3))
for p in ('A','B'):
    f=S[p+'_fc_W'];h=S[p+'_head_W']
    print(p, "FC (index, row sum, norm, bias, centered head norm)")
    ix=np.argsort(f.sum(1))
    print(np.round(np.stack([ix,f[ix].sum(1),np.linalg.norm(f[ix],axis=1),
                            S[p+'_fc_b'][ix],np.linalg.norm(h-h.mean(0),axis=0)[ix]],1),3))
print("torch available", bool(importlib.util.find_spec('torch')))
if importlib.util.find_spec('torch'):
    import torch
    torch.set_num_threads(2)
    g=torch.Generator().manual_seed(42)
    t=torch.rand(8,generator=g).numpy()
    rs=np.random.RandomState(42)
    u=rs.randint(0,2**32,size=8,dtype=np.uint32)
    print("torch uniform",t)
    print("MT lower24", (u&0xffffff)/2**24)
