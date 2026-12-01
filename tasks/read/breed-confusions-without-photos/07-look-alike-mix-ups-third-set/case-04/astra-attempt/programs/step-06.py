# WHY: Reweight algebraic paths by functions of each layer's own bias and weight norms.
# No input, forward activation, behavioral loss, or fitted quantity is used.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=np.asarray(W["conv1_w"]); rgb=C.sum((2,3))
frac=(rgb**2).sum(1)/15/(C*C).sum((1,2,3))
H=np.asarray(W["fc2_w"]); H-=H.mean(0) if H.flags.writeable else 0
# Explicit copy because supplied arrays may be read-only.
H=np.array(W["fc2_w"]); H-=H.mean(0)
mats=[]; stats=[]
for name in ["fc1","conv6","conv5","conv4","conv3","conv2"]:
    a=np.asarray(W[name+"_w"]); bias=np.asarray(W[name+"_b"])
    if a.ndim==2:
        b=a.copy(); n=np.linalg.norm(a,axis=1); s=a.sum(1)
    elif name=="conv4":
        b=np.zeros((96,96))
        for i in range(96):
            b[i,(i//24)*24:(i//24+1)*24]=a[i].sum((1,2))
        b+=np.eye(96)
        n=np.sqrt((a*a).sum((1,2,3))+1+2*a[np.arange(96),np.arange(96)%24,1,1])
        s=b.sum(1)
    else:
        b=a.sum((2,3)); n=np.sqrt((a*a).sum((1,2,3))); s=b.sum(1)
    mats.append(b); stats.append((bias,n,s))
res={}
for m in [0,.25,.4,.6,1.0]:
    for scale in [.6,1.0]:
        z=H.copy()
        for b,(bias,n,s) in zip(mats,stats):
            gate=ndtr((bias+m*s)/(scale*n+1e-9))
            z=(z*gate)@b
        z=z-z.mean(0)
        z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
        res[f"m{m}_s{scale}"]=z
        print("\nm,scale",m,scale)
        print("RGB | lowpass RGB\n",np.column_stack([z@rgb,z@(rgb*frac[:,None])]))
        print("texture",z@np.sqrt((C*C).sum((1,2,3))-(rgb*rgb).sum(1)/15))
np.savez("/work/bias_weighted_paths.npz",**res)
