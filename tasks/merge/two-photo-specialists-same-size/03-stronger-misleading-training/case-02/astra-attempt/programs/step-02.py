# WHY: Examine ranks, row/column norms, and weight correlations to identify mergeable structure without evaluating a network.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
for p in ["conv6_w", "fc1_w"]:
    for s in ["base","A","B"]:
        v=W[s+"_"+p].reshape(128,-1)
        sv=np.linalg.svd(v,compute_uv=False)
        print(s,p,"singular",sv)
        print(s,p,"rownorm quant",np.quantile(np.linalg.norm(v,axis=1),[0,.1,.25,.5,.75,.9,1]))
        if p=="fc1_w":
            print(s,p,"colnorm quant",np.quantile(np.linalg.norm(v,axis=0),[0,.1,.25,.5,.75,.9,1]))
    for s,t in [("A","base"),("B","base"),("A","B")]:
        d=(W[s+"_"+p]-W[t+"_"+p]).reshape(128,-1)
        print("delta",s,t,p,"singular",np.linalg.svd(d,compute_uv=False))
for s in ["base","A","B"]:
    for p in ["conv6_w","fc1_w"]:
        v=W[s+"_"+p].reshape(128,-1)
        c=v@v.T/np.linalg.norm(v,axis=1)[:,None]/np.linalg.norm(v,axis=1)[None,:]
        np.fill_diagonal(c,0)
        inds=np.unravel_index(np.argsort(c.ravel())[-12:],c.shape)
        print("high correlations",s,p,list(zip(inds[0],inds[1],c[inds])))
    out=W[s+"_fc2_w"]
    print(s,"fc2 col norm",np.linalg.norm(out-out.mean(0,keepdims=True),axis=0))
