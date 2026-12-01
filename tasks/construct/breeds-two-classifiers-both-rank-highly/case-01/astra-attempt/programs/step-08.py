# WHY: Derive per-filter pooling envelope shifts from kernel-difference norms, without evaluating a network.
import sys, numpy as np
sys.path.insert(0,"/work")
from weight_design import spatial_cov
S=np.load("/work/source_weights.npz")
O=np.load("/work/affine_offsets.npz")
B=np.load("/work/backbone.npz"); M=np.load("/work/backbone_maps.npz")
def contrast_shift(W,cin,length=1.5,scale=1.0):
    o,c,h,w=W.shape
    phase=np.zeros((4,o,c,h+1,w+1))
    for k,(di,dj) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        phase[k,:,:,di:di+h,dj:dj+w]=W
    phase-=phase.mean(axis=0)
    p=np.array([(i,j) for i in range(h+1) for j in range(w+1)],float)
    C=spatial_cov(p,p,length)
    D=phase.reshape(4,o,c,-1)
    var=np.einsum("pocn,cd,nm,podm->o",D,cin,C,D,optimize=True)/4
    return 1.15*scale*np.sqrt(np.maximum(var,0))
np.set_printoptions(precision=3,suppress=True)
out={}
from weight_design import kernel_channel_metric
for l in range(1,4):
    mu=O["t2_b%d_offset"%l]
    if l==1:
        A=np.eye(3);mup=np.ones(3);cin=.6*np.ones((3,3))+.4*np.eye(3)
    else:
        A=M["A%d"%(l-1)];mup=O["t2_b%d_offset"%(l-1)]
        cin=kernel_channel_metric(B["c%d_w"%(l-1)])
    sw=np.einsum("ocij,c,ck->okij",S["t2_b%d_w"%l],mup,A)/mu[:,None,None,None]
    sh=contrast_shift(sw,cin,length=2 if l==1 else 1.5)
    print("layer",l,"kernel contrast offsets",sh)
    print("range/median",sh.min(),np.median(sh),sh.max())
    out["shift%d"%l]=sh
np.savez("/work/kernel_pool_shifts.npz",**out)
with open("/work/weight_design.py","a") as f:
    f.write("\n"+__import__("inspect").getsource(contrast_shift) if False else "")
