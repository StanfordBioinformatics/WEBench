# WHY: Measure downstream weight changes and update signs to identify removable channels from weights alone.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=220)
for p in ["A","B"]:
    d6=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    d1=W[p+"_fc1_w"]-W["base_fc1_w"]
    down=np.linalg.norm(d1,axis=0)
    print("\n",p,"conv6 records: channel, downstream change, positive delta fraction, bias change")
    for i in np.argsort(down):
        print(i,round(down[i],4),round(np.mean(d6[i]>0),3),round(float(W[p+"_conv6_b"][i]-W["base_conv6_b"][i]),4))
    print("fc1 delta row positive fractions",np.mean(d1>0,axis=1))
    c=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    print("fc2 centered column norms",np.linalg.norm(c,axis=0))
    print("fc1 base-scaled residual: minimal columnwise regression of source onto base (weight-space only)")
    base=W["base_fc1_w"]
    scale=np.sum(base*W[p+"_fc1_w"],axis=0)/np.sum(base*base,axis=0)
    err=np.linalg.norm(W[p+"_fc1_w"]-base*scale,axis=0)
    print("scales",scale)
    print("residuals",err)
