# WHY: Inspect sign structure, channel importance, and source alignment using weights only.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
qs=[0,.05,.1,.25,.5,.75,.9,.95,1]
for p in ["base_","A_","B_"]:
    c=w[p+"conv6_w"].reshape(128,-1)
    f=w[p+"fc1_w"]; o=w[p+"fc2_w"]
    print("\n",p)
    for name,a in [("conv6 row mean",c.mean(1)),("conv6 positive fraction",(c>0).mean(1)),
                   ("conv6 bias",w[p+"conv6_b"]),("fc1 row mean",f.mean(1)),
                   ("fc1 positive fraction",(f>0).mean(1)),("fc1 bias",w[p+"fc1_b"]),
                   ("fc2 column norm",np.linalg.norm(o-o.mean(0),axis=0)),
                   ("fc1 column norm",np.linalg.norm(f,axis=0))]:
        print(name,np.quantile(a,qs))
    print("nonpositive fc1 rows",np.where((f<=0).all(1))[0])
for l in ["conv6_w","fc1_w"]:
    a=w["A_"+l].reshape(128,-1); b=w["B_"+l].reshape(128,-1); c=w["base_"+l].reshape(128,-1)
    for name,x,y in [("A/B",a,b),("A/base",a,c),("B/base",b,c)]:
        cos=(x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
        print(l,name,"row cosine",np.quantile(cos,qs))
    print(l,"largest A/B difference rows",
          sorted(enumerate(np.linalg.norm(a-b,axis=1)),key=lambda x:-x[1])[:15])
for p in ["A_","B_"]:
    f=w[p+"fc1_w"]
    o=w[p+"fc2_w"]-w[p+"fc2_w"].mean(0)
    print(p,"fc1 rows (index, sum, max, bias, head norm)")
    for i in range(128):
        print(i,round(f[i].sum(),3),round(f[i].max(),3),round(w[p+"fc1_b"][i],3),round(np.linalg.norm(o[:,i]),3),end="; ")
    print()
