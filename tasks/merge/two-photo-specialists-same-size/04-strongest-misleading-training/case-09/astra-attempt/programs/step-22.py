# WHY: Apply stated sign-regime rules and inspect the resulting weight-only linear-map ranks and spectra.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
r=np.load("/work/sign_measurements.npz")
masks={}; maps=[]
for p in ["A","B"]:
    c=r[p+"_conv6"].transpose(1,0,2,3).reshape(128,-1)
    h=r[p+"_fc1"].T
    dc=W[p+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(dc,full_matrices=False)
    t=u[:,0]*s[0]
    if t.mean()<0:t=-t
    cp=(t>.4)&(np.median(c,axis=1)>1)
    cd=(np.median(c,axis=1)<-1.5)&(np.quantile(c,.9,axis=1)<0)
    cn=~(cp|cd)
    df=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1)
    hp=(np.median(h,axis=1)>1.25)&(df<.45)
    hd=(np.median(h,axis=1)<-1.5)&(np.quantile(h,.9,axis=1)<0)
    hn=~(hp|hd)
    for k,a in [("cp",cp),("cd",cd),("cn",cn),("hp",hp),("hd",hd),("hn",hn)]:
        masks[p+"_"+k]=np.flatnonzero(a)
        print(p,k,np.sum(a),np.flatnonzero(a))
    # Class contrasts remove the irrelevant common-logit direction.
    o=W[p+"_fc2_w"][:7]-W[p+"_fc2_w"][7:]
    f=W[p+"_fc1_w"]
    L=np.vstack([f[hn][:,cp],o[:,hp]@f[hp][:,cp]])@W[p+"_conv6_w"].reshape(128,-1)[cp]
    scale=np.r_[np.linalg.norm(o[:,hn],axis=0),np.ones(7)]
    scale=np.maximum(scale,.05)
    maps.append(L*scale[:,None])
    ss=np.linalg.svd(L*scale[:,None],compute_uv=False)
    print(p,"weighted linear map shape",L.shape,"singular values",ss)
full=np.vstack(maps)
sv=np.linalg.svd(full,compute_uv=False)
budget=128-sum(len(masks[p+"_cn"]) for p in ["A","B"])
print("conv6 nonlinear count",128-budget,"linear budget",budget,"linear rows",len(full))
print("fc1 required",sum(len(masks[p+"_hn"])+14 for p in ["A","B"]))
print("joint sv",sv)
print("truncated relative Frobenius residual",np.linalg.norm(sv[budget:])/np.linalg.norm(sv))
np.savez("/work/fold_masks.npz",**masks)
