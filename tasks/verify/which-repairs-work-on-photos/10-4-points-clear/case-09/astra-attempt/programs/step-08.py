# WHY: Construct a fixed, unlabeled synthetic probe batch for the permitted EXECUTE interface; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(81471)
X=np.zeros((16,3,64,64),dtype=np.float64)
X[1]=-2
X[2]=2
yy,xx=np.meshgrid(np.linspace(-1,1,64),np.linspace(-1,1,64),indexing="ij")
X[3]=np.broadcast_to(2*xx,(3,64,64))
X[4]=np.broadcast_to(2*yy,(3,64,64))
X[5]=np.broadcast_to((((np.arange(64)[:,None]//8+np.arange(64)[None,:]//8)%2)*4-2),(3,64,64))
for k,sigma in enumerate([0,0.8,1.5,3,5,8],start=6):
    v=rng.normal(size=(3,64,64))
    if sigma: v=gaussian_filter(v,(0,sigma,sigma))
    v=v/(np.std(v)+1e-12)
    X[k]=np.clip(v,-2,2)
for k,(mean,scale) in enumerate([(-1.0,.5),(0.,.7),(.6,.6),(-.4,1.0)],start=12):
    v=gaussian_filter(rng.normal(size=(64,64)),3)
    v=v/(np.std(v)+1e-12)
    base=np.stack([v*1.0,v*.9,v*.8])
    X[k]=np.clip(base*scale+mean,-2,2)
np.save("/work/source_probes.npy",X)
print("Saved",X.shape,"range",X.min(),X.max())
