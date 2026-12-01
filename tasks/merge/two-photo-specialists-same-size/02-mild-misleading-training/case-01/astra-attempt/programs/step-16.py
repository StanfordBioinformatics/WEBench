# WHY: Diagnose correlated residual activity and low-rank weight updates; no weight fitting or network execution.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for pre in ["A","B"]:
    print("\n",pre)
    df=W[pre+"_fc1_w"]-W["base_fc1_w"]
    low=np.argsort(np.linalg.norm(df,axis=1))[:64]
    high=np.argsort(np.linalg.norm(df,axis=1))[64:]
    for k in [1,2,3]:
        p=np.load("/work/pass_%d.npz"%k)
        h=p[pre+"__fc1"]
        print("pass",k,"low-change mean per image",h[:,low].mean(1))
        print("pass",k,"high-change mean per image",h[:,high].mean(1))
    h=np.concatenate([np.load("/work/pass_%d.npz"%k)[pre+"__fc1"] for k in [1,2,3]])
    for name,ix in [("low",low),("high",high)]:
        s=np.linalg.svd(h[:,ix],compute_uv=False)
        print(name,"fc1 activation singular values",s[:12],"rank1 fraction",s[0]**2/s.dot(s))
    # Singular geometry of weight changes after removing the per-column common update.
    for layer in ["conv6_w","fc1_w"]:
        d=(W[pre+"_"+layer]-W["base_"+layer]).reshape(128,-1)
        u,s,vh=np.linalg.svd(d,full_matrices=False)
        rowres=np.linalg.norm(d-(d@vh[:2].T)@vh[:2],axis=1)
        print(layer,"rank2-residual quantiles",np.quantile(rowres,[0,.1,.25,.5,.75,.9,1]))
        print("small-residual ids",np.argsort(rowres)[:64])
