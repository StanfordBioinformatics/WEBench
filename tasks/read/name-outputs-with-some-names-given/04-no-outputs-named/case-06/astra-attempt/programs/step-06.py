# WHY: Align weight-derived class directions across learned channel matrices using weight-only least squares.
import numpy as np
from scipy.optimize import nnls
D=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def expand4(a):
    z=np.zeros((96,96))
    for g in range(4):z[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
    return z
mats=[D["fc1_w"]]
for l in (6,5,4,3,2):
    m=D[f"conv{l}_w"].sum(axis=(2,3))
    if l==4:m=expand4(m)+np.eye(96)
    mats.append(m)
F=D["fc2_w"]-D["fc2_w"].mean(axis=0,keepdims=True)
B=D["conv1_w"]
rgb=B.sum(axis=(2,3))
tex=np.linalg.norm((B-B.mean(axis=(2,3),keepdims=True)).reshape(32,-1),axis=1)
stats=np.stack([rgb.sum(axis=1),rgb[:,0]-rgb[:,2],rgb[:,0]+rgb[:,2]-2*rgb[:,1],tex],axis=1)
stats=(stats-stats.mean(0))/stats.std(0)
allout={}
for lam in (.01,.1,1.,10.):
    p=F.copy()
    for m in mats:
        scale=np.linalg.norm(m,2)
        aug=np.vstack([m,np.sqrt(lam)*scale*np.eye(m.shape[1])])
        p=np.stack([nnls(aug,np.r_[v,np.zeros(m.shape[1])],maxiter=3000)[0] for v in p])
        p-=p.mean(axis=0,keepdims=True)
        p/=np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12)
    allout[str(lam)]=p
    print("\nregularization",lam,"[luminance,warmth,magenta,spatial-filter energy]")
    print(np.round(p@stats,2))
    print("RGB least-squares kernel alignment",np.round(p@np.linalg.pinv(rgb.T),2))
np.savez("/work/alignment_paths.npz",**allout)
