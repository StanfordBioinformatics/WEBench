# WHY: Compare a fixed family of algebraic backprojections with different
# rectification cutoffs and filter scalings, all computed solely from weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
F=np.asarray(W["fc2_w"]); F=F-F.mean(0)
mats={k:np.asarray(W[f"conv{k}_w"]).sum((2,3)) for k in [2,3,5,6]}
mats[4]=np.eye(96)
for g in range(4):
    mats[4][24*g:24*(g+1),24*g:24*(g+1)]+=W["conv4_w"][24*g:24*(g+1)].sum((2,3))
rgb=np.asarray(W["conv1_w"]).sum((2,3))
axes=np.array([[1,1,1],[1,0,-1],[-.5,1,-.5]]).T
axes/=np.linalg.norm(axes,axis=0)
norms=np.linalg.norm(np.asarray(W["conv1_w"]).reshape(32,-1),axis=1)
save={}
for cutoff in [2,3,4,5,6,7]:
    p=np.maximum(F@W["fc1_w"],0)
    for k in [6,5,4,3,2]:
        p=p@mats[k]
        if k>=cutoff: p=np.maximum(p,0)
    save[f"cut{cutoff}"]=p
    for power in [0,2]:
        col=(p/norms[None,:]**power)@rgb@axes
        col-=col.mean(0)
        col/=np.maximum(np.sqrt((col**2).mean(0)),1e-12)
        print(f"Rectification through transpose layer {cutoff}; first-filter norm power {power}")
        print(col)
np.savez("/work/cutoff_signatures.npz",**save)
