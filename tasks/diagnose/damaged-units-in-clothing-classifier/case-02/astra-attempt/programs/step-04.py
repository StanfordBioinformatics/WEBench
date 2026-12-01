# WHY: Validate the initializer model and quantify weight-only cross-layer and spatial relationships.
import numpy as np, importlib.util, itertools
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz"); a=z["W1"]; v=z["W2"]; w=z["W3"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("torch available:",importlib.util.find_spec("torch") is not None)
if importlib.util.find_spec("torch") is not None:
    import torch
    torch.manual_seed(0)
    print("torch first weights",torch.empty(8).uniform_(-1/28,1/28).numpy())
rng=np.random.RandomState(0)
raw=rng.randint(0,2**32,size=8,dtype=np.uint32)
print("numpy initializer",((raw&0xffffff)/2**24*2-1)/28)
print("W2 rows min,max,norm; b2; W3 col norm:")
print(np.column_stack([v.min(1),v.max(1),np.linalg.norm(v,axis=1),z["b2"],np.linalg.norm(w,axis=0)]))
# Gram alignment after spatial smoothing and removal of spatially constant offsets.
C=w@v
C-=C.mean(0)
for sigma in [0,1,2,4,6]:
    aa=np.stack([gaussian_filter(row.reshape(28,28),sigma).ravel() for row in a])
    aa-=aa.mean(1,keepdims=True)
    g=aa@aa.T
    mats={"outgoing":v.T@v,"centered_class":C.T@C,
          "positive_outgoing":np.maximum(v,0).T@np.maximum(v,0)}
    ix=np.triu_indices(12,1)
    for name,gg in mats.items():
        corr=np.corrcoef(g[ix],gg[ix])[0,1]
        # Best 9-unit subsets for scale-free pairwise Gram consistency.
        scores=[]
        for keep in itertools.combinations(range(12),9):
            ii,jj=np.triu_indices(9,1); sub=np.array(keep)
            xx=g[sub[ii],sub[jj]]; yy=gg[sub[ii],sub[jj]]
            r=np.corrcoef(xx,yy)[0,1]
            scores.append((r,tuple(sorted(set(range(12))-set(keep)))))
        scores.sort(reverse=True)
        print("sigma",sigma,name,"overall",corr,"top subsets",scores[:5])
