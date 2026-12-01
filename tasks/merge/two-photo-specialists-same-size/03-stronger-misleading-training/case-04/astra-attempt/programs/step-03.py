# WHY: Analyze ranks, channel correlations, and weight-update geometry only.
import numpy as np
w = np.load("/work/source_weights.npz")
np.set_printoptions(precision=4, suppress=True, linewidth=150)
for layer in ["conv6_w", "fc1_w", "fc2_w"]:
    for s in ["base", "A", "B"]:
        m = w[s+"_"+layer].reshape(w[s+"_"+layer].shape[0], -1)
        sv = np.linalg.svd(m, compute_uv=False)
        rn = np.linalg.norm(m, axis=1)
        corr = (m / rn[:,None]) @ (m / rn[:,None]).T
        np.fill_diagonal(corr, -2)
        print(s, layer, "row norms quantiles", np.quantile(rn,[0,.1,.25,.5,.75,.9,1]))
        print("singular values", sv[::max(1,len(sv)//16)], "energy rank",
              [int(np.searchsorted(np.cumsum(sv**2)/sum(sv**2),p)+1) for p in [.9,.99,.999]])
        print("max row cos", np.quantile(corr.max(1),[0,.25,.5,.75,1]))
    if layer != "fc2_w":
        for s in ["A","B"]:
            d = (w[s+"_"+layer]-w["base_"+layer]).reshape(128,-1)
            sv = np.linalg.svd(d,compute_uv=False)
            print(s, layer, "delta spectrum", sv[::8])
for s in ["base","A","B"]:
    print(s, "conv6 biases", w[s+"_conv6_b"])
    print(s, "fc1 row sums", np.quantile(w[s+"_fc1_w"].sum(1),[0,.1,.25,.5,.75,.9,1]))
    print(s, "fc1 negative fraction", np.mean(w[s+"_fc1_w"]<0))
for layer in ["conv6_w","fc1_w"]:
    a=w["A_"+layer].reshape(128,-1); b=w["B_"+layer].reshape(128,-1)
    corr=(a/np.linalg.norm(a,axis=1)[:,None])@(b/np.linalg.norm(b,axis=1)[:,None]).T
    print(layer, "A-B same index cos", np.quantile(np.diag(corr),[0,.1,.25,.5,.75,.9,1]))
    print(layer, "best cross cos", np.quantile(corr.max(1),[0,.1,.25,.5,.75,.9,1]),
          "matching same", np.sum(corr.argmax(1)==np.arange(128)))
