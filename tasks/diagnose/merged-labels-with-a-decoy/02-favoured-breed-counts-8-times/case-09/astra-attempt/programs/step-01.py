# WHY: Summarize supplied head weights; no network inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
V=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
names=["Birman","Bombay","British Shorthair","Chihuahua","Miniature Pinscher","Persian","Pomeranian","Ragdoll","Russian Blue","Shiba Inu","Siamese","Sphynx"]
print("class name                 bias      mean       std       norm     positive   quantiles(.05,.25,.5,.75,.95)")
for j,n in enumerate(names):
    print(j, f"{n:20s}",f"{b[j]: .5f}",f"{V[j].mean(): .5f}",f"{V[j].std(): .5f}",f"{np.linalg.norm(V[j]): .5f}",
          f"{(V[j]>0).mean(): .3f}", np.quantile(V[j],[.05,.25,.5,.75,.95]))
print("fc1 row-mean range",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc2 row cosines:\n",(V@V.T)/(np.linalg.norm(V,axis=1)[:,None]*np.linalg.norm(V,axis=1)[None,:]))
print("fc2 column mean quantiles",np.quantile(V.mean(0),[0,.1,.25,.5,.75,.9,1]))
