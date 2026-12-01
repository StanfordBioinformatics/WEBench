# WHY: Diagnose activation regimes from Pass 1 and inspect associated weight structure; no weight fitting.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
r=np.load("/work/pass_1.npz")
for pre in ("A","B"):
    print("\n",pre)
    for layer in ("conv6","fc1"):
        z=r[pre+"__"+layer]
        if layer=="conv6":
            av=z.mean((2,3))
            mn=z.min((0,2,3))
            frac=(z>0).mean((0,2,3))
        else:
            av=z
            mn=z.min(0)
            frac=(z>0).mean(0)
        dx=(W[pre+"_"+layer+"_w"]-W["base_"+layer+"_w"]).reshape(128,-1)
        print(layer,"counts always positive",int((mn>0).sum()),
              "zero",int((av.max(0)==0).sum()))
        print("index : four means ; positive fraction ; delta norm")
        for i in range(128):
            print(i,np.round(av[:,i],3),round(float(frac[i]),3),round(float(np.linalg.norm(dx[i])),3))
        ix=np.flatnonzero(mn>0)
        w=W[pre+"_"+layer+"_w"].reshape(128,-1)[ix]
        if len(ix):
            print("Always-positive weight singular values",np.linalg.svd(w,compute_uv=False)[:20])
            print("Always-positive mean response singular values",np.linalg.svd(av[:,ix],compute_uv=False))
