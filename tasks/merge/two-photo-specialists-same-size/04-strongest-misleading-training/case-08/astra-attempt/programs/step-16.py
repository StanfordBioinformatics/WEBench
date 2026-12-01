# WHY: Construct compression maps and allocate the fixed width using only weight tensors and weight-space residuals.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
save={}
records=[]
for p in ["A","B"]:
    base=W["base_conv6_w"].reshape(128,-1)
    c=W[p+"_conv6_w"].reshape(128,-1)
    d=c-base
    u,s,v=np.linalg.svd(d,full_matrices=False)
    co=u[:,0]*s[0]
    if co.sum()<0: co=-co
    scale=(c*base).sum(1)/(base*base).sum(1)
    eligible=np.where(co>.5)[0]
    carrier=eligible[np.argsort(scale[eligible])[:42]]
    rest=np.setdiff1d(np.arange(128),carrier)
    seed=rest[(co[rest]>.05)&(co[rest]<.4)]
    direction=d[seed].mean(0)
    for _ in range(12):
        cosine=d@direction/(np.linalg.norm(d,axis=1)*np.linalg.norm(direction))
        suppress=rest[np.argsort(cosine[rest])[-24:]]
        direction=d[suppress].mean(0)
    core=np.setdiff1d(rest,suppress)
    assert len(core)==62
    mapping=np.zeros((128,64))
    mapping[core,np.arange(62)]=1
    mapping[carrier,62]=1
    mapping[suppress,63]=1
    cnew=np.vstack([c[core],c[carrier].mean(0),c[suppress].mean(0)])
    b=W[p+"_conv6_b"]
    bnew=np.r_[b[core],b[carrier].mean(),b[suppress].mean()]
    f=W[p+"_fc1_w"]@mapping
    fb=W[p+"_fc1_b"]
    h=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(axis=0,keepdims=True)
    importance=np.maximum(np.linalg.norm(h,axis=0),1e-8)
    delta=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1)
    low=np.where(delta<.5)[0]
    high=np.where(delta>=.5)[0]
    # A purely weight-derived metric: composed linear covectors plus a residual coefficient guard.
    fm=f.copy()
    fm[:,63]=0
    composed=fm@cnew
    composed_bias=fb+fm@bnew
    z=np.c_[composed,composed_bias,.5*fm,.5*fb]
    initial=low[f[low,62]>=0]
    other=low[f[low,62]<0]
    centers=np.vstack([np.average(z[initial],axis=0,weights=importance[initial]),
                       np.average(z[other],axis=0,weights=importance[other])])
    labels=np.zeros(len(low),dtype=int)
    for _ in range(50):
        dist=((z[low,None,:]-centers[None,:,:])**2).sum(2)
        newlabels=dist.argmin(1)
        centers=np.vstack([np.average(z[low[newlabels==j]],axis=0,
                                      weights=importance[low[newlabels==j]]) for j in range(2)])
        if np.array_equal(newlabels,labels):
            labels=newlabels
            break
        labels=newlabels
    residual=((z[low]-centers[labels])**2).sum(1)*importance[low]**2
    print("\n",p,"conv6 exact",core,"carrier",np.sort(carrier),"suppressive",np.sort(suppress))
    print(p,"fc1 exact",high)
    for j in range(2):
        print(p,"fc1 auxiliary cluster",j,low[labels==j])
    order=np.argsort(residual)[::-1]
    print(p,"largest weighted parameter residuals",np.c_[low[order[:12]],residual[order[:12]],delta[low[order[:12]]]])
    for i,r in zip(low,residual): records.append((float(r),p,int(i)))
    for key,value in {"c6_w":cnew.reshape(64,128,7,1),"c6_b":bnew,"map":mapping,
                      "f1_w":f,"f1_b":fb,"head":h,"importance":importance,
                      "low":low,"high":high,"labels":labels,"metric":z,
                      "carrier":np.sort(carrier),"suppress":np.sort(suppress),"core":core}.items():
        save[p+"_"+key]=value
records.sort(reverse=True)
print("Extra exact fc1 unit chosen solely by weighted parameter residual:",records[0])
save["extra_source"]=np.array(records[0][1])
save["extra_unit"]=np.array(records[0][2])
np.savez("/work/packing_design.npz",**save)
