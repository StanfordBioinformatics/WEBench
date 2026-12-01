# WHY: Analyze only weight structure, spectra, and sign certificates to identify compressible or shareable units.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
qs=[0,.05,.1,.25,.5,.75,.9,.95,1]
for layer in ["conv6","fc1"]:
    print("\nLAYER",layer)
    mats={p:np.asarray(W[p+"_"+layer+"_w"]).reshape(128,-1) for p in ["base","A","B"]}
    for p,m in mats.items():
        b=W[p+"_"+layer+"_b"]
        print(p,"row norm quantiles",np.quantile(np.linalg.norm(m,axis=1),qs))
        print(p,"positive weight fraction by row",np.quantile(np.mean(m>0,axis=1),qs))
        print(p,"bias quantiles",np.quantile(b,qs))
        print(p,"certainly dead",np.flatnonzero((np.max(m,axis=1)<=0)&(b<=0)))
        if p!="base":
            d=m-mats["base"]
            s=np.linalg.svd(d,compute_uv=False)
            print(p,"delta singular values",s[:24])
            print(p,"delta spectrum cumulative energy",[(r,round(float(np.sum(s[:r]**2)/np.sum(s**2)),5)) for r in [1,2,4,8,16,32,64,96]])
            print(p,"delta row norm quantiles",np.quantile(np.linalg.norm(d,axis=1),qs))
    a,b=mats["A"],mats["B"]
    print("A/B row cosines",np.quantile(np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)),qs))
    print("delta A/B cosine",np.vdot(a-mats["base"],b-mats["base"])/np.linalg.norm(a-mats["base"])/np.linalg.norm(b-mats["base"]))
for p in ["A","B"]:
    v=W[p+"_fc2_w"]; vc=v-v.mean(axis=0)
    print("\n",p,"fc2 centered column norms",np.quantile(np.linalg.norm(vc,axis=0),qs))
    print(p,"fc2 column norms",np.quantile(np.linalg.norm(v,axis=0),qs))
    print(p,"fc1 rows most negative",np.argsort(np.mean(W[p+"_fc1_w"],axis=1))[:20])
    print(p,"fc2 singular",np.linalg.svd(vc,compute_uv=False))
