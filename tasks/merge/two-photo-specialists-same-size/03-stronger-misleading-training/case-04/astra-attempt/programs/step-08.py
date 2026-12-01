# WHY: Identify suppression and linearization signatures from weight changes alone.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for s in ["A","B"]:
    d6=(w[s+"_conv6_w"]-w["base_conv6_w"]).reshape(128,-1)
    d1=w[s+"_fc1_w"]-w["base_fc1_w"]
    print("\n",s,"conv6: id | fc1 column change | positive delta fraction | delta norm | delta bias")
    cs=np.linalg.norm(d1,axis=0)
    for i in np.argsort(cs):
        print(i,round(cs[i],4),round(np.mean(d6[i]>0),3),round(np.linalg.norm(d6[i]),4),
              round(float(w[s+"_conv6_b"][i]-w["base_conv6_b"][i]),5))
    print(s,"fc1: delta row cosines with mean; row change; bias change; centered outgoing norm")
    dc=d1.mean(0); dc/=np.linalg.norm(dc)
    a=d1@dc
    out=w[s+"_fc2_w"]-w[s+"_fc2_w"].mean(0)
    for i in np.argsort(a):
        print(i,round(a[i],4),round(np.linalg.norm(d1[i]),4),
              round(float(w[s+"_fc1_b"][i]-w["base_fc1_b"][i]),5),
              round(np.linalg.norm(out[:,i]),4))
