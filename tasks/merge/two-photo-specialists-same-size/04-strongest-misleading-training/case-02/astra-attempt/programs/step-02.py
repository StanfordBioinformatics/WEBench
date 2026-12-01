# WHY: Examine weight spectra, centered output importance, and row similarities without running any network.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=150)
for s in ["base","A","B"]:
    print("\nSOURCE",s)
    for layer in ["conv6_w","fc1_w","fc2_w"]:
        m=np.asarray(W[s+"_"+layer]).reshape(W[s+"_"+layer].shape[0],-1)
        sv=np.linalg.svd(m,compute_uv=False)
        print(layer,"singular values",sv)
        if layer!="fc2_w":
            norms=np.linalg.norm(m,axis=1)
            cos=m@m.T/norms[:,None]/norms[None,:]
            np.fill_diagonal(cos,-np.inf)
            print("nearest row cosine quantiles",np.quantile(cos.max(axis=1),[0,.25,.5,.75,.9,1]))
    out=np.asarray(W[s+"_fc2_w"])
    centered=out-out.mean(axis=0)
    imp=np.linalg.norm(centered,axis=0)
    print("centered fc2 column norms",imp)
    print("fc1 column norm quantiles",np.quantile(np.linalg.norm(W[s+"_fc1_w"],axis=0),[0,.1,.25,.5,.75,.9,1]))
for layer in ["conv6_w","fc1_w"]:
    a=W["A_"+layer].reshape(128,-1)
    b=W["B_"+layer].reshape(128,-1)
    an=np.linalg.norm(a,axis=1); bn=np.linalg.norm(b,axis=1)
    cos=a@b.T/an[:,None]/bn[None,:]
    print("\nA-B",layer,"same index cosine quantiles",np.quantile(np.diag(cos),[0,.1,.25,.5,.75,.9,1]))
    print("best cosine quantiles",np.quantile(cos.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
    for s in ["A","B"]:
        d=W[s+"_"+layer].reshape(128,-1)-W["base_"+layer].reshape(128,-1)
        print(s,layer,"delta singular values",np.linalg.svd(d,compute_uv=False)[:35])
