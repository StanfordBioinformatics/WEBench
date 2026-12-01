# WHY: Solve weight/bias alignment equations suggested by folded batch
# normalisation. Targets are supplied bias tensors, not network behavior.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=170)
sizes={1:64,2:32,3:16,4:8,5:8,6:8}
strides={1:2,2:2,3:1,4:1,5:1,6:1}
dils={1:1,2:1,3:2,4:1,5:1,6:1}
cs={}
ms={}
for i in range(1,7):
    k=W[f"conv{i}_w"]
    co,ci,kh,kw=k.shape
    hw=sizes[i]; s=strides[i]; d=dils[i]
    oh=hw//s
    pad_h=d*(kh//2);pad_w=d*(kw//2)
    fy=np.array([np.mean((np.arange(oh)*s-pad_h+y*d>=0)&(np.arange(oh)*s-pad_h+y*d<hw)) for y in range(kh)])
    fx=np.array([np.mean((np.arange(oh)*s-pad_w+x*d>=0)&(np.arange(oh)*s-pad_w+x*d<hw)) for x in range(kw)])
    c=np.einsum("oiyx,y,x->oi",k,fy,fx)
    if i==4:
        cc=np.zeros((96,96))
        for g in range(4):
            cc[g*24:(g+1)*24,g*24:(g+1)*24]=c[g*24:(g+1)*24]
        c=cc
    cs[f"c{i}"]=c
    b=W[f"conv{i}_b"]
    if i==1:
        m=np.linalg.lstsq(c,-b,rcond=None)[0]
    else:
        # Mild shrinkage toward a common nonnegative channel offset.
        scale=np.linalg.norm(c,2)
        aug=np.vstack([c,0.03*scale*np.eye(c.shape[1])])
        tar=np.r_[-b,np.full(c.shape[1],0.03*scale*0.4)]
        m=nnls(aug,tar)[0]
    residual=c@m+b
    ms[f"before_c{i}"]=m
    print("conv",i,"estimated preceding offset:",m)
    print("bias rms",np.sqrt(np.mean(b*b)),"residual rms",np.sqrt(np.mean(residual**2)),
          "residual range",residual.min(),residual.max())
np.savez("/work/bias_alignments.npz",**ms,**cs)
