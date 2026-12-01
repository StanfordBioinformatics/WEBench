# WHY: Analyze previously returned activations to diagnose stable-sign and suppressed-channel structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for pre in ["A","B"]:
    ps=[np.load("/work/pass_%d.npz"%k) for k in [2,3]]
    f=np.concatenate([p[pre+"__conv6"] for p in ps])
    g=np.concatenate([p[pre+"__pooled"] for p in ps])
    h=np.concatenate([p[pre+"__fc1"] for p in ps])
    print("\n",pre)
    print("g means",g.mean(0))
    print("g maxima",g.max(0))
    print("conv6 positive fraction",(f>0).mean((0,2,3)))
    print("g > threshold counts",[(t,int(sum(g.max(0)>t))) for t in [0,.001,.01,.05,.1,.2,.5,1]])
    print("fc1 minimum",h.min(0))
    print("fc1 maximum",h.max(0))
    print("fc1 always positive",np.flatnonzero(h.min(0)>0))
    print("fc1 always zero",np.flatnonzero(h.max(0)==0))
    print("fc1 mixed",np.flatnonzero((h.min(0)==0)&(h.max(0)>0)))
    print("fc1 counts",(sum(h.min(0)>0),sum(h.max(0)==0),sum((h.min(0)==0)&(h.max(0)>0))))
