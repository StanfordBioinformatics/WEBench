# WHY: Inspect only supplied weights, including spectra and filter similarities, to design a weight-only compression.
import numpy as np
from scipy.linalg import svdvals
print(type(W))
print(list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f'conv{l}_w'],dtype=np.float64)
    gam=np.asarray(W[f'bn{l}_gamma'],dtype=np.float64)
    beta=np.asarray(W[f'bn{l}_beta'],dtype=np.float64)
    mean=np.asarray(W[f'bn{l}_mean'],dtype=np.float64)
    var=np.asarray(W[f'bn{l}_var'],dtype=np.float64)
    b=np.asarray(W[f'conv{l}_b'],dtype=np.float64)
    s=gam/np.sqrt(var+1e-5)
    A=(w*s[:,None,None,None]).reshape(len(s),-1)
    c=s*(b-mean)+beta
    vals=svdvals(A)
    print("layer",l,"raw norm",np.linalg.norm(w),"folded",np.linalg.norm(A),
          "gamma range", [gam.min(),np.median(gam),gam.max()],
          "beta", [beta.min(),np.median(beta),beta.max()],
          "folded bias", [c.min(),np.median(c),c.max()])
    print("sv",np.round(vals[:25],4))
    print("energy ranks",[(k,round(float(np.sum(vals[:k]**2)/np.sum(vals**2)),5)) for k in (8,16,32,64) if k<=len(vals)])
    if l==6:
        norm=np.linalg.norm(A,axis=1)
        cosine=(A@A.T)/norm[:,None]/norm[None,:]
        np.fill_diagonal(cosine,0)
        print("largest cosine per filter",np.round(np.sort(cosine.max(1)),4))
        print("bn6 beta",np.round(beta,3))
        print("bn6 gamma",np.round(gam,3))
for name in ['fc1_w','fc1_b','fc2_w','fc2_b']:
    v=np.asarray(W[name])
    print(name, v.shape, "range",v.min(),v.max(),"norm",np.linalg.norm(v))
    if v.ndim==2:
        print("sv",np.round(svdvals(v)[:40],4))
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
