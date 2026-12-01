# WHY: Inspect supplied weights and compare specialist layers without running any network.
import numpy as np
print("Keys:", list(W.keys()))
for layer in ["conv6_w","conv6_b","fc1_w","fc1_b","fc2_w","fc2_b"]:
    print("\n",layer)
    for prefix in ["base","A","B"]:
        x=np.asarray(W[prefix+"_"+layer])
        print(prefix, x.shape, "norm",np.linalg.norm(x),"range",(x.min(),x.max()),
              "abs quantiles",np.quantile(np.abs(x),[0,.25,.5,.75,.9,.99,1]))
    if layer[:3] != "fc2":
        a,b,c=[np.asarray(W[p+"_"+layer]) for p in ["A","B","base"]]
        print("dist A-base, B-base, A-B",*[np.linalg.norm(v) for v in [a-c,b-c,a-b]])
for layer in ["conv6_w","fc1_w"]:
    print("\nSVD",layer)
    for prefix in ["base","A","B"]:
        m=W[prefix+"_"+layer].reshape(128,-1)
        s=np.linalg.svd(m,compute_uv=False)
        print(prefix,"row norm quantiles",np.quantile(np.linalg.norm(m,axis=1),[0,.1,.25,.5,.75,.9,1]),
              "singular values",s[::8])
print("attn",np.linalg.norm(W["base_attn_q"]))
