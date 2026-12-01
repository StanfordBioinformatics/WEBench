# WHY: Examine per-unit weight changes and downstream connections for compact specialist structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for pre in ["A","B"]:
    print("\n",pre,"fc1: index, row norm, delta norm, bias, head-column norm, centered-head-column norm, head mean")
    w=W[pre+"_fc1_w"]; d=w-W["base_fc1_w"]; o=W[pre+"_fc2_w"]
    for i in range(128):
        print(i, *np.round([np.linalg.norm(w[i]),np.linalg.norm(d[i]),W[pre+"_fc1_b"][i],
                            np.linalg.norm(o[:,i]),np.linalg.norm(o[:,i]-o[:,i].mean()),o[:,i].mean()],4))
    print(pre,"conv6: index, row norm, delta norm, bias, downstream col norm, downstream col mean")
    w=W[pre+"_conv6_w"].reshape(128,-1); d=w-W["base_conv6_w"].reshape(128,-1); o=W[pre+"_fc1_w"]
    for i in range(128):
        print(i, *np.round([np.linalg.norm(w[i]),np.linalg.norm(d[i]),W[pre+"_conv6_b"][i],
                            np.linalg.norm(o[:,i]),o[:,i].mean()],4))
