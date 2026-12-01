# WHY: Examine channel structure and spectra of weights and deltas; no network is evaluated.
import numpy as np
from scipy.linalg import svdvals
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for s in ["base", "A", "B"]:
    print("\nSOURCE",s)
    for layer in ["conv6", "fc1", "fc2"]:
        w=W[s+"_"+layer+"_w"].reshape(W[s+"_"+layer+"_w"].shape[0], -1)
        norms=np.linalg.norm(w,axis=1)
        sv=svdvals(w)
        print(layer,"row norm quantiles",np.quantile(norms,[0,.1,.25,.5,.75,.9,1]))
        print(layer,"singular values",sv[:24],"tail",sv[-8:])
        if layer != "fc2":
            gram=w@w.T/(norms[:,None]*norms[None,:])
            np.fill_diagonal(gram,-np.inf)
            print("max row cos quantiles",np.quantile(gram.max(1),[0,.25,.5,.75,.9,1]))
    print("fc2 column norms",np.linalg.norm(W[s+"_fc2_w"],axis=0))
for a,b in [("A","base"),("B","base"),("A","B")]:
    for layer in ["conv6","fc1"]:
        w=(W[a+"_"+layer+"_w"]-W[b+"_"+layer+"_w"]).reshape(128,-1)
        sv=svdvals(w)
        print(a,b,layer,"delta sv",sv[:30],"tail",sv[-8:])
        print("delta row norm",np.linalg.norm(w,axis=1))
