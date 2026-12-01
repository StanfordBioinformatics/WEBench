# WHY: Diagnose rank, channel similarity, and head importance from the supplied weights only.
import numpy as np
from scipy.linalg import svdvals
np.set_printoptions(precision=5, suppress=True, linewidth=160)
for name in ["base_conv5_w","base_conv6_w","A_conv6_w","B_conv6_w",
             "base_fc1_w","A_fc1_w","B_fc1_w"]:
    v = W[name].reshape(128,-1)
    s = svdvals(v)
    print(name, "singulars:", s)
    b = W[name[:-1]+"b"]
    z = np.c_[v,b]
    z /= np.linalg.norm(z,axis=1,keepdims=True)
    c = z @ z.T
    np.fill_diagonal(c, -2)
    print("nearest cosine quantiles", np.quantile(c.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
for layer in ["conv6_w","fc1_w"]:
    for a,b in [("A","base"),("B","base"),("A","B")]:
        v=(W[a+"_"+layer]-W[b+"_"+layer]).reshape(128,-1)
        print("delta",a,b,layer,"singulars",svdvals(v))
for p in ["A","B"]:
    head=W[p+"_fc2_w"]
    head=head-head.mean(axis=0,keepdims=True)
    print(p,"head column norms",np.linalg.norm(head,axis=0))
    print(p,"fc1 row norms",np.linalg.norm(W[p+"_fc1_w"],axis=1))
