# WHY: Inspect effective fc1 weight structure on diagnostic active-channel subsets and compare weight-change directions.
import numpy as np
p=np.load("/work/pass_1.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for pre in ["A","B"]:
    print("\n",pre)
    g=p[pre+"__pooled"].mean(0)
    order=np.argsort(g)
    for n in [48,56,64,72]:
        ids=order[-n:]
        fw=W[pre+"_fc1_w"][:,ids]
        norm=np.linalg.norm(fw,axis=1)
        wn=fw/np.maximum(norm[:,None],1e-10)
        sim=wn@wn.T;np.fill_diagonal(sim,-1)
        print("subset",n,"row norm quantiles",np.quantile(norm,[0,.1,.25,.5,.75,.9,1]),
              "max cosine quantiles",np.quantile(sim.max(1),[0,.1,.25,.5,.75,.9,1]))
    ids=order[-64:]
    fw=W[pre+"_fc1_w"][:,ids]
    print("fc1 effective row norms",np.linalg.norm(fw,axis=1))
    s=np.linalg.svd(fw,compute_uv=False)
    print("fc1 effective singular values",s[:24],s[-8:])
    dc=(W[pre+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    low=order[:64]; high=order[64:]
    for lab,ix in [("low",low),("high",high)]:
        m=dc[ix]
        print(lab,"conv6 delta rank",np.linalg.svd(m,compute_uv=False)[:12])
        print(lab,"mean deltanorm",np.linalg.norm(m,axis=1).mean(),"mean row sum",m.sum(1).mean())
    # Low-rank shape of the set of fc1 rows with the smallest changes.
    df=W[pre+"_fc1_w"]-W["base_fc1_w"]
    ix=np.argsort(np.linalg.norm(df,axis=1))[:64]
    z=fw[ix]
    print("low-change fc1 singular values",np.linalg.svd(z,compute_uv=False)[:16])
    print("low-change fc1 row sums",np.quantile(z.sum(1),[0,.1,.5,.9,1]))
