# WHY: Analyze weight spectra, channel similarity, and downstream importance to identify a weight-only merge mechanism.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for layer in ["conv6_w", "fc1_w"]:
    print("\nLAYER", layer)
    for s in ["base", "A", "B"]:
        m = W[s+"_"+layer].reshape(128,-1)
        norms = np.linalg.norm(m,axis=1)
        sv = np.linalg.svd(m,compute_uv=False)
        gram = (m/norms[:,None]) @ (m/norms[:,None]).T
        np.fill_diagonal(gram,-2)
        print(s, "norm quantiles", np.quantile(norms,[0,.1,.25,.5,.75,.9,1]))
        print("singular values", sv[:20], "...", sv[-10:])
        print("max row cos quantiles", np.quantile(gram.max(1),[0,.1,.5,.9,1]))
    a,b,z = [W[s+"_"+layer].reshape(128,-1) for s in ["A","B","base"]]
    for name,m in [("A-base",a-z),("B-base",b-z),("A-B",a-b)]:
        sv=np.linalg.svd(m,compute_uv=False)
        print(name, "singular values",sv[:25], "...",sv[-10:])
        print("row norm quantiles",np.quantile(np.linalg.norm(m,axis=1),[0,.1,.25,.5,.75,.9,1]))
    cos=np.sum(a*b,1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
    print("same index A B cosine", cos)
for s in ["base","A","B"]:
    m=W[s+"_fc2_w"]
    imp=np.linalg.norm(m-m.mean(axis=0),axis=0)
    print("\n",s,"fc2 centered col norms",imp)
    print(s,"fc1 row norms",np.linalg.norm(W[s+"_fc1_w"],axis=1))
    print(s,"fc1 col norms",np.linalg.norm(W[s+"_fc1_w"],axis=0))
    print(s,"conv6 biases",W[s+"_conv6_b"])
