# WHY: Examine weight-derived regime indicators; activation summaries are printed only as diagnostics.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    print("\n",p)
    for name,act in [("conv6_w","conv6"),("fc1_w","fc1")]:
        a=W[p+"_"+name].reshape(128,-1); base=W["base_"+name].reshape(128,-1)
        d=a-base; u,s,v=np.linalg.svd(d,full_matrices=False)
        t=d@v[0]
        if np.corrcoef(t,np.linalg.norm(d,axis=1))[0,1]<0: t=-t
        resid=np.sqrt(np.maximum(0,np.sum(d*d,axis=1)-t*t))
        x=r[p+"__"+act]
        dims=(0,2,3) if act=="conv6" else (0,)
        zm=(x==0).mean(axis=dims); mn=x.mean(axis=dims)
        sd=x.std(axis=dims)
        print(name,"index / delta norm / top projection / residual / observed zero frac / mean / std")
        for start in range(0,128,16):
            ids=np.arange(start,start+16)
            print(np.column_stack([ids,np.linalg.norm(d,axis=1)[ids],t[ids],resid[ids],zm[ids],mn[ids],sd[ids]]))
