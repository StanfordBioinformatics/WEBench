# WHY: Inspect directional concentration of parameter updates to separate regularization signatures using weights only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for s in ["A","B"]:
    print("\nSOURCE",s)
    for layer in ["conv6","fc1"]:
        d=W[s+"_"+layer+"_w"].reshape(128,-1)-W["base_"+layer+"_w"].reshape(128,-1)
        means=d.mean(1); norms=np.linalg.norm(d,axis=1)
        concentration=means*np.sqrt(d.shape[1])/norms
        frac=(d>0).mean(1)
        tab=np.c_[np.arange(128),concentration,frac,norms]
        print(layer,"index / cosine with constant direction / fraction positive delta / delta norm")
        print(tab[np.argsort(concentration)])
