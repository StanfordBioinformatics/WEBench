# WHY: Inspect weight structure and channel redundancy without evaluating the network.
import numpy as np
from scipy.linalg import svdvals
print(type(W), list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f"conv{l}_w"],dtype=np.float64)
    s=np.asarray(W[f"bn{l}_gamma"])/np.sqrt(np.asarray(W[f"bn{l}_var"])+1e-5)
    b=s*(np.asarray(W[f"conv{l}_b"])-np.asarray(W[f"bn{l}_mean"]))+np.asarray(W[f"bn{l}_beta"])
    f=(w*s[:,None,None,None]).reshape(len(w),-1)
    norms=np.linalg.norm(f,axis=1)
    u=f/norms[:,None]
    corr=u@u.T
    np.fill_diagonal(corr,-2)
    sv=svdvals(f)
    print("\nLayer",l,"norm quantiles",np.quantile(norms,[0,.1,.5,.9,1]),
          "folded bias",np.quantile(b,[0,.1,.5,.9,1]))
    print("nearest cosine quantiles",np.quantile(corr.max(1),[0,.1,.5,.9,1]))
    print("singular values",sv[:35], "tail",sv[-5:])
a=np.asarray(W["fc1_w"],dtype=np.float64)
print("\nfc1 singular values",svdvals(a))
print("fc1 column norm quantiles",np.quantile(np.linalg.norm(a,axis=0),[0,.1,.5,.9,1]))
print("fc1 bias quantiles",np.quantile(W["fc1_b"],[0,.1,.5,.9,1]))
