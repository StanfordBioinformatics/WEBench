# WHY: Diagnose shared structure using weight comparisons and saved activation summaries, without fitting weights to activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    print("\n",p)
    for layer in ["conv6","fc1"]:
        d=W[p+"_"+layer+"_w"].reshape(128,-1)-W["base_"+layer+"_w"].reshape(128,-1)
        n=np.linalg.norm(d,axis=1)
        c=d@d.T/(n[:,None]*n[None,:])
        np.fill_diagonal(c,-2)
        best=c.max(1)
        print(layer,"nearest delta cosine quantiles",np.percentile(best,[0,25,50,75,90,100]))
        pairs=sorted([(best[i],i,int(c[i].argmax())) for i in range(128)],reverse=True)
        print("top delta pairs",pairs[:12])
        if layer=="conv6":
            u,s,v=np.linalg.svd(d,full_matrices=False)
            coef=u[:,0]*s[0]*np.sign(v[0].sum())
            ids=np.where(coef < -0.8)[0]
            a=r[p+"__pooled"]
        else:
            ids=np.where(best>.9)[0]
            a=r[p+"__fc1"]
        print("diagnostic subset",ids)
        if len(ids):
            z=a[:,ids]
            print("per-image mean, std, min, max of subset",np.c_[z.mean(1),z.std(1),z.min(1),z.max(1)])
            print("subset centered activation singular values",np.linalg.svd(z-z.mean(0),compute_uv=False))
    x=r[p+"__conv5"].transpose(1,0,2,3).reshape(128,-1)
    print("conv5 zero channels",np.where(x.max(1)==0)[0])
    print("conv5 mean quantiles",np.percentile(x.mean(1),[0,10,25,50,75,90,100]))
    print("conv5 active fractions",np.mean(x>0,axis=1))
