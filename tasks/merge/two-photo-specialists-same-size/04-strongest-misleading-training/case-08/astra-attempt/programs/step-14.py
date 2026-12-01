# WHY: Derive tentative carrier/suppressive groups solely from weight changes and inspect the resulting fc1 geometry.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
out={}
for p in ["A","B"]:
    base=W["base_conv6_w"].reshape(128,-1)
    c=W[p+"_conv6_w"].reshape(128,-1)
    d=c-base
    u,s,v=np.linalg.svd(d,full_matrices=False)
    co=u[:,0]*s[0]
    if co.sum()<0: co=-co
    scale=(c*base).sum(1)/(base*base).sum(1)
    eligible=np.where(co>.5)[0]
    carrier=eligible[np.argsort(scale[eligible])[:48]]
    rest=np.setdiff1d(np.arange(128),carrier)
    seed=rest[(co[rest]>.05)&(co[rest]<.4)]
    # A common suppressive update direction is estimated from weight tensors, not activations.
    direction=d[seed].mean(0)
    for _ in range(10):
        cos=d@direction/(np.linalg.norm(d,axis=1)*np.linalg.norm(direction))
        dead=rest[np.argsort(cos[rest])[-32:]]
        direction=d[dead].mean(0)
    core=np.setdiff1d(rest,dead)
    print("\n",p,"carrier",np.sort(carrier),"dead",np.sort(dead),"core",core)
    print("suppressive direction cosine sorted",np.c_[rest[np.argsort(cos[rest])],np.sort(cos[rest])])
    f=W[p+"_fc1_w"]
    comp=np.c_[f[:,core],f[:,carrier].sum(1),W[p+"_fc1_b"]]
    dn=np.linalg.norm(f-W["base_fc1_w"],axis=1)
    low=np.where(dn<.5)[0]
    z=comp[low]; norms=np.linalg.norm(z,axis=1)
    cc=z@z.T/(norms[:,None]*norms[None,:])
    np.fill_diagonal(cc,0)
    print("compressed fc1 nearest cosine low-change",np.quantile(cc.max(1),[0,.1,.25,.5,.75,.9,1]))
    print("compressed fc1 common-input coefficients",np.c_[np.arange(128),comp[:,-2]])
    out[p+"_c6_carrier"]=np.sort(carrier)
    out[p+"_c6_dead"]=np.sort(dead)
    out[p+"_c6_core"]=core
np.savez("/work/tentative_groups.npz",**out)
