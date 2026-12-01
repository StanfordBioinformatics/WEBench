# WHY: Compare output-row signatures using weight-only column statistics and matrix products.
import numpy as np
v=np.asarray(W["fc2_w"]); u=np.asarray(W["fc1_w"]); b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("fc2 row cosine similarities")
print(v@v.T/np.outer(np.linalg.norm(v,axis=1),np.linalg.norm(v,axis=1)))
print("fc1 column/row summaries")
rmean=u.mean(axis=1); rstd=u.std(axis=1)
print("fc1 row means",rmean)
signals = {
    "all": np.ones(128),
    "fc1 mean top half": (rmean>=np.median(rmean)).astype(float),
    "fc1 mean bottom half": (rmean<np.median(rmean)).astype(float),
    "fc1 norm top half": (np.linalg.norm(u,axis=1)>=np.median(np.linalg.norm(u,axis=1))).astype(float),
    "fc2 column norm top half": (np.linalg.norm(v,axis=0)>=np.median(np.linalg.norm(v,axis=0))).astype(float),
    "fc2 column norm bottom half": (np.linalg.norm(v,axis=0)<np.median(np.linalg.norm(v,axis=0))).astype(float),
    "fc2 column max > .1": (v.max(axis=0)>.1).astype(float),
    "fc2 column min < -.12": (v.min(axis=0)<-.12).astype(float),
}
for name,s in signals.items():
    print(name, "n",int(s.sum()), "weighted row means",v@s/s.sum())
print("Direct weight product fc2 @ fc1 row means:",(v@u).mean(axis=1))
print("fc2 column means",v.mean(axis=0))
print("fc2 positive per row",np.sum(v>0,axis=1))
print("fc2 greater .08 per row",np.sum(v>.08,axis=1))
print("fc2 greater .1 per row",np.sum(v>.1,axis=1))
print("bias",b)
