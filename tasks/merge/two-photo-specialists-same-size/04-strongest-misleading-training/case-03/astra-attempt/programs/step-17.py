# WHY: Analyze sign stability in EXECUTE results and weight-change consistency, without regression or behavioral optimization.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
summary={}
for pre in ("A","B"):
    print("\n",pre)
    for layer in ("conv6","fc1"):
        z=np.concatenate([np.load(f"/work/pass_{p}.npz")[pre+"__"+layer] for p in range(2,6)],axis=0)
        axes=(0,2,3) if z.ndim==4 else (0,)
        mn=z.min(axis=axes)
        mx=z.max(axis=axes)
        av=z.mean(axis=axes)
        frac=(z>0).mean(axis=axes)
        print(layer,"zero",int((mx==0).sum()),"strictly positive",int((mn>0).sum()))
        print("zero indices",np.flatnonzero(mx==0))
        print("positive indices",np.flatnonzero(mn>0))
        print("sorted minima",np.sort(mn[mn>0]))
        print("index : min, max, mean, positive fraction")
        for i in range(128):
            print(i,np.round([mn[i],mx[i],av[i],frac[i]],4),end="; ")
            if i%4==3: print()
        summary[pre+"_"+layer+"_min"]=mn
        summary[pre+"_"+layer+"_max"]=mx
        summary[pre+"_"+layer+"_mean"]=av
        summary[pre+"_"+layer+"_fraction"]=frac
np.savez("/work/sign_diagnostics.npz",**summary)
