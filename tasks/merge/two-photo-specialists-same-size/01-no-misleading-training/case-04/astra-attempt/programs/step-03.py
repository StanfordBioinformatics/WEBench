# WHY: Identify possible dormant channels from weight shifts and downstream connectivity; no activations are computed.
import numpy as np
np.set_printoptions(precision=4, linewidth=180, suppress=True)
for p in ("A","B"):
    print("\nNETWORK",p)
    for name in ("conv6_w","fc1_w"):
        x = W[p+"_"+name].reshape(128,-1)
        z = W["base_"+name].reshape(128,-1)
        d = x-z
        print(name, "delta singular values first 20",np.linalg.svd(d,compute_uv=False)[:20])
        print("row sum sorted (index, sum, delta sum, bias)")
        ix = np.argsort(x.sum(1))
        bname = name[:-1]+"b"
        print(np.c_[ix,x.sum(1)[ix],d.sum(1)[ix],W[p+"_"+bname][ix]])
    print("fc1 input-column norms quantiles",np.quantile(np.linalg.norm(W[p+"_fc1_w"],axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("fc2 output-column norms quantiles",np.quantile(np.linalg.norm(W[p+"_fc2_w"],axis=0),[0,.1,.25,.5,.75,.9,1]))
for name in ("conv6_w","fc1_w"):
    a,b,c=[W[p+"_"+name].reshape(128,-1) for p in ("A","B","base")]
    print(name, "A-B norm",np.linalg.norm(a-b),
          "delta correlation",np.sum((a-c)*(b-c))/(np.linalg.norm(a-c)*np.linalg.norm(b-c)))
