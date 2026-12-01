# WHY: Diagnose redundancy in already-recorded activations and compare weight geometry without fitting.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
r=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    print("\n",p)
    for layer in ["conv6","fc1"]:
        a=r[p+"__"+layer]
        if a.ndim==4: a=a.transpose(0,2,3,1).reshape(-1,128)
        centered=a-a.mean(0)
        norms=np.linalg.norm(centered,axis=0)
        corr=centered.T@centered/(norms[:,None]*norms[None,:]+1e-30)
        np.fill_diagonal(corr,-2)
        print(layer,"max centered correlation quantiles",np.quantile(corr.max(0),[0,.25,.5,.75,.9,1]))
        for j in ([12,13,25,27,49,79,81,82,84,94,124] if layer=="conv6" else [0,4,7,10,16,25,64,80,92]):
            ix=np.argsort(corr[j])[-4:][::-1]
            print(j,"closest",ix,"correlations",corr[j,ix])
    c=W[p+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    frac=(d<0).mean(1)
    prot=d[frac>.9].mean(0)
    cos=d@prot/np.linalg.norm(d,axis=1)/np.linalg.norm(prot)
    res=np.linalg.norm(d-(d@prot/np.dot(prot,prot))[:,None]*prot,axis=1)
    print("suppression-prototype cosine sorted",np.sort(cos))
    print("indices",np.argsort(cos))
    print("residual norm sorted",np.sort(res))
    print("indices",np.argsort(res))
    print("conv6 bias delta",W[p+"_conv6_b"]-W["base_conv6_b"])
