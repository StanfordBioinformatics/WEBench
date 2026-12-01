# WHY: Analyze existing measurements and weight structure to assess affine-folding opportunities; no fitting is performed.
import numpy as np
Z=np.load("/work/source_weights.npz"); P=np.load("/work/pass_1.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=190)
for p in ["A","B"]:
    f=P[p+"__conv6"]; g=P[p+"__pooled"]; h=P[p+"__fc1"]
    print("\n",p,"conv6: index, mean, pooled std, spatial std, nonzero frac, weight-update norm")
    d=np.linalg.norm((Z[p+"_conv6_w"]-Z["base_conv6_w"]).reshape(128,-1),axis=1)
    stat=np.stack([np.arange(128),f.mean((0,2,3)),g.std(0),f.std((0,2,3)),(f>0).mean((0,2,3)),d],axis=1)
    print(stat[np.argsort(stat[:,1])])
    print(p,"fc1: index, mean, std, min, max, weight-update norm")
    d=np.linalg.norm(Z[p+"_fc1_w"]-Z["base_fc1_w"],axis=1)
    stat=np.stack([np.arange(128),h.mean(0),h.std(0),h.min(0),h.max(0),d],axis=1)
    print(stat[np.argsort(stat[:,1])])
