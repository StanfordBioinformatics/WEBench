# WHY: Compare update signs and directions using weights only; report diagnostic probe activity alongside them.
import numpy as np
p=np.load("/work/pass_1.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for pre in ["A","B"]:
    print("\n",pre)
    for layer,act in [("conv6_w","pooled"),("fc1_w","fc1")]:
        d=(W[pre+"_"+layer]-W["base_"+layer]).reshape(128,-1)
        dn=np.linalg.norm(d,axis=1)
        pos=(d>0).mean(1)
        sums=d.sum(1)
        ac=p[pre+"__"+act]
        print(layer,"idx norm sum positive-fraction probe-mean probe-min(1:)")
        for i in np.argsort(dn):
            print(i,*np.round([dn[i],sums[i],pos[i],ac[:,i].mean(),ac[1:,i].min()],3))
        # Pairwise cosine structure among small changes.
        ix=np.argsort(dn)[:64]
        z=d[ix]/dn[ix,None]
        cor=z@z.T
        print("low-change mean pairwise delta cosine", (cor.sum()-64)/(64*63))
