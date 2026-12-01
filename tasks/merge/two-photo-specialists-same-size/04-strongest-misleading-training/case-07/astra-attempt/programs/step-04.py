# WHY: Look for weight-level signatures of suppressed conv6 channels and fc1 units.
import numpy as np
D=np.load("/work/source.npz")
for s in ("A","B"):
    c=D[s+"_conv6_w"].reshape(128,-1); c0=D["base_conv6_w"].reshape(128,-1)
    f=D[s+"_fc1_w"]; f0=D["base_fc1_w"]
    u,z,v=np.linalg.svd(c-c0,full_matrices=False)
    if v[0].sum()<0:
        u[:,0]*=-1; v[0]*=-1
    print("\n",s,"dominant delta input direction: min/max/mean",
          v[0].min(),v[0].max(),v[0].mean(),"positive fraction",np.mean(v[0]>0))
    print("channel: conv6 mean, delta mean, rank1 coefficient, bias; fc1 mean, delta mean, bias; centered fc2 norm")
    fc2=D[s+"_fc2_w"]; out=np.linalg.norm(fc2-fc2.mean(axis=0),axis=0)
    for i in range(128):
        print(i,*[round(float(x),5) for x in
              (c[i].mean(),(c-c0)[i].mean(),u[i,0]*z[0],D[s+"_conv6_b"][i],
               f[i].mean(),(f-f0)[i].mean(),D[s+"_fc1_b"][i],out[i])])
    print("conv6 row mean quantiles",np.quantile(c.mean(axis=1),np.linspace(0,1,9)))
    print("fc1 row mean quantiles",np.quantile(f.mean(axis=1),np.linspace(0,1,9)))
