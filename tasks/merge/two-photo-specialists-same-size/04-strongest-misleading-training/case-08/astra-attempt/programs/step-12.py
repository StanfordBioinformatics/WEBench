# WHY: Inspect weight-space retention and downstream changes to identify structured groups, without behavioral fitting.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
for p in ["A","B"]:
    base=W["base_conv6_w"].reshape(128,-1)
    a=W[p+"_conv6_w"].reshape(128,-1)
    d=a-base
    u,s,v=np.linalg.svd(d,full_matrices=False)
    co=u[:,0]*s[0]
    if co.sum()<0: co=-co
    scale=(a*base).sum(1)/(base*base).sum(1)
    res=np.linalg.norm(a-scale[:,None]*base,axis=1)
    dout=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=0)
    print(p,"conv6 index, base scale, common coefficient, row residual, downstream change")
    for i in np.argsort(scale):
        print(i,*[round(float(x),3) for x in [scale[i],co[i],res[i],dout[i]]])
    f=W[p+"_fc1_w"]; fb=W["base_fc1_w"]
    fs=(f*fb).sum(1)/(fb*fb).sum(1)
    fd=np.linalg.norm(f-fb,axis=1)
    print(p,"fc1 base scales in low vs high change groups",
          np.quantile(fs[fd<.5],[0,.1,.5,.9,1]),np.quantile(fs[fd>=.5],[0,.1,.5,.9,1]))
