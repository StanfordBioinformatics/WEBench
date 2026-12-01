# WHY: Identify shared repair directions and algebraic head transformations without computing activations or outputs.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
D1 = [W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]
D2 = [W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]
for i,j in ((0,8),(1,7),(3,6),(2,4)):
    print("\nPAIR",i,j)
    for n,ds in ((1,D1),(2,D2)):
        x,y=ds[i],ds[j]
        for part,ix in (("all",slice(None)),("weights",slice(None,-1)),("bias",slice(-1,None))):
            xx,yy=x[:,ix],y[:,ix]
            scale=np.sum(xx*yy)/np.sum(xx*xx)
            res=yy-scale*xx
            print("layer",n,part,"scale j/i",scale,"residual norm",np.linalg.norm(res),
                  "relative",np.linalg.norm(res)/np.linalg.norm(yy))
        if n==1:
            ux,sx,vx=np.linalg.svd(x,full_matrices=False)
            uy,sy,vy=np.linalg.svd(y,full_matrices=False)
            rx=(sx>1e-8).sum(); ry=(sy>1e-8).sum()
            print("subspace cosines U",np.linalg.svd(ux[:,:rx].T@uy[:,:ry],compute_uv=False))
            print("subspace cosines V",np.linalg.svd(vx[:rx]@vy[:ry].T,compute_uv=False))
B=W["fc2_w"]; C=B-B.mean(1,keepdims=True)
for j,d in enumerate(D2):
    dc=d[:,:-1]-d[:,:-1].mean(1,keepdims=True)
    mix=np.linalg.lstsq(C.T,dc.T,rcond=None)[0].T
    res=dc-mix@C
    print("\ncand",j,"centered fc2 edit outside source row space norm",np.linalg.norm(res),
          "relative",np.linalg.norm(res)/max(np.linalg.norm(dc),1e-15))
    if j==5:
        print("row-mixing edit matrix:",mix)
for j in range(10):
    m=D1[j][:,:-1].mean(1); db=D1[j][:,-1]
    print("cand",j,"fc1 mean-step quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]),
          "bias-step range",db.min(),db.max(),"corr with mean step",np.corrcoef(m,db)[0,1] if np.linalg.norm(db)>0 else None)
