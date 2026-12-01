# WHY: Inspect elementwise update signs; this is weight analysis only.
import numpy as np
M=np.load("/work/weight_masks.npz")
for pre in ["A","B"]:
    dc=(W[pre+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    d=W[pre+"_fc1_w"]-W["base_fc1_w"]
    pos=np.linalg.norm(np.maximum(dc,0),axis=1)
    neg=np.linalg.norm(np.minimum(dc,0),axis=1)
    frac=(dc>0).mean(1)
    cs=M[pre+"_conv6_residual_score"]
    print("\n",pre,"conv6 sign quantiles",np.round(np.quantile(frac,[0,.1,.25,.5,.75,.9,1]),3))
    print("index, positive_delta_norm, negative_delta_norm, positive_fraction, column_score")
    for j in np.argsort(pos)[::-1]:
        print(j,*np.round([pos[j],neg[j],frac[j],cs[j]],3))
    print("fc1 positive update norm sorted",np.round(np.sort(np.linalg.norm(np.maximum(d,0),axis=1)),3))
