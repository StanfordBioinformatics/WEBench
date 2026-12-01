# WHY: Summarize sign stability from saved EXECUTE results and inspect corresponding weights, without evaluating a network.
import numpy as np
p=np.load("/work/pass_1.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for pre in ["A","B"]:
    f=p[pre+"__conv6"]
    frac=(f[1:]>0).mean((0,2,3))
    mn=f[1:].min((0,2,3))
    mean=f[1:].mean((0,2,3))
    print("\n",pre,"conv6 fraction positive quantiles",np.quantile(frac,[0,.1,.25,.5,.75,.9,1]))
    print("always positive",np.flatnonzero(frac==1))
    print("fraction .99+",np.flatnonzero(frac>=.99))
    print("fraction .9+",np.flatnonzero(frac>=.9))
    print("never positive",np.flatnonzero(frac==0))
    print("switching",np.flatnonzero((frac>0)&(frac<1)))
    print("pos-frac",frac)
    ww=W[pre+"_conv6_w"].reshape(128,-1)
    for lab,ix in [("positive",np.flatnonzero(frac>.9)),("zero",np.flatnonzero(frac==0))]:
        print(lab,"weights positive fraction",np.quantile((ww[ix]>0).mean(1),[0,.25,.5,.75,1]))
        print(lab,"weights sums",np.quantile(ww[ix].sum(1),[0,.25,.5,.75,1]))
    h=p[pre+"__fc1"][1:]
    pos=np.flatnonzero(h.min(0)>0)
    dead=np.flatnonzero(h.max(0)==0)
    mixed=np.flatnonzero((h.min(0)==0)&(h.max(0)>0))
    print("fc1 positive",len(pos),pos)
    print("fc1 zero",len(dead),dead)
    print("fc1 mixed",len(mixed),mixed)
