# WHY: Analyze singular spectra and row similarities of weights and task deltas.
import numpy as np
from scipy.spatial.distance import cdist
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for layer in ["conv5_w","conv6_w","fc1_w"]:
    for pre in (["base_"] if layer=="conv5_w" else ["base_","A_","B_"]):
        a=w[pre+layer].reshape(128,-1)
        s=np.linalg.svd(a,compute_uv=False)
        n=np.linalg.norm(a,axis=1)
        cos=a@a.T/np.outer(n,n)
        np.fill_diagonal(cos,-2)
        print(pre+layer,"sv",s[::8],"tail",s[-8:])
        print("row norm quantiles",np.quantile(n,[0,.1,.25,.5,.75,.9,1]),
              "nearest cos quantiles",np.quantile(cos.max(1),[0,.25,.5,.75,.9,1]))
    if layer!="conv5_w":
        for p,q in [("A_","base_"),("B_","base_"),("A_","B_")]:
            d=(w[p+layer]-w[q+layer]).reshape(128,-1)
            s=np.linalg.svd(d,compute_uv=False)
            print(p+"-"+q+layer,"sv",s[:16],"mid",s[16::8],"tail",s[-8:])
for pre in ["A_","B_"]:
    print(pre+"fc2 spectra",np.linalg.svd(w[pre+"fc2_w"],compute_uv=False))
