# WHY: Characterize correlations and rank in already-returned activations, without evaluating networks or fitting weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
p=np.load("/work/pass_1.npz")
for s in ["A","B"]:
    for layer in ["conv6","fc1"]:
        a=p[s+"__"+layer]
        if layer=="conv6":
            a=a.transpose(0,2,3,1).reshape(-1,128)
        norms=np.linalg.norm(a,axis=0)
        cos=(a.T@a)/np.maximum(norms[:,None]*norms[None,:],1e-30)
        np.fill_diagonal(cos,-2)
        print(s,layer,"max cosine quantiles",np.quantile(cos.max(1),[0,.25,.5,.75,.9,1]))
        print("sv",np.linalg.svd(a,compute_uv=False)[:20])
        edges=np.argwhere(np.triu(cos>.995,1))
        print("pairs cosine>.995",len(edges),edges[:80])
    h=p[s+"__fc1"]
    ix=[1,3,8,13,15,17,24,30,31,37,38,39] if s=="A" else [0,7,10,16,23,30,34,35,36,37,41,45]
    print(s,"selected fc1 activations\n",h[:,ix])
