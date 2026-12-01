# WHY: Refine regime inference using parameter signs and weight-derived subspaces only.
import numpy as np
D=np.load("/work/source.npz")
save={}
for s in ("A","B"):
    d=(D[s+"_conv6_w"]-D["base_conv6_w"]).reshape(128,-1)
    u,z,v=np.linalg.svd(d,full_matrices=False)
    q=u[:,:3]*z[:3]
    if v[0].sum()<0: q[:,0]*=-1
    pos=np.linalg.norm(np.maximum(d,0),axis=1)
    neg=np.linalg.norm(np.minimum(d,0),axis=1)
    off=pos/(pos+neg)<.35
    on=(q[:,0]<-.85)&(abs(q[:,2])<.5)&(~off)
    free=~(on|off)
    print(s,"conv6 counts on/off/free",on.sum(),off.sum(),free.sum())
    print("on",np.flatnonzero(on).tolist(),"free",np.flatnonzero(free).tolist())
    for key,mask in (("c0",on),("c1",off),("c2",free)):
        save[s+"_"+key]=np.flatnonzero(mask)
    df=D[s+"_fc1_w"]-D["base_fc1_w"]
    dp=df[:,on]
    pos=np.linalg.norm(np.maximum(dp,0),axis=1)
    neg=np.linalg.norm(np.minimum(dp,0),axis=1)
    ratio=pos/(pos+neg)
    score=D[s+"_fc1_w"]@on.astype(float)/np.sqrt(on.sum())
    norm=np.linalg.norm(df,axis=1)
    out=D[s+"_fc2_w"]; out=np.linalg.norm(out-out.mean(axis=0),axis=0)
    print("fc1 index: signed coupling, update norm, on-column positive fraction, on-column residual, output norm")
    for i in np.argsort(score):
        resid=np.linalg.norm(dp[i]-dp[i].mean())
        print(i,*np.round([score[i],norm[i],ratio[i],resid,out[i]],4))
np.savez("/work/conv6_regimes.npz",**save)
