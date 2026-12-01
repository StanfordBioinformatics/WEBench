# WHY: Identify suppression and affine-region signatures using only parameter differences and coefficient signs.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for s in ["A","B"]:
    c=W[s+"_conv6_w"].reshape(128,-1)
    dc=c-W["base_conv6_w"].reshape(128,-1)
    f=W[s+"_fc1_w"]; df=f-W["base_fc1_w"]
    pos=np.mean(dc>0,axis=1)
    coldelta=np.linalg.norm(df,axis=0)
    print("\n",s,"conv6: index, positive-update fraction, fc1-column change")
    print(np.c_[np.arange(128),pos,coldelta])
    print("sorted positive-update fractions",np.sort(pos))
    print("sorted fc1 column changes",np.sort(coldelta))
    for threshold in [.05,.10,.15,.20,.25,.30,.35,.40]:
        keep=np.where(pos>threshold)[0]
        if len(keep):
            mins=f[:,keep].min(1)
            print("threshold",threshold,"channels",len(keep),
                  "fc1 all nonnegative",np.sum(mins>=0),
                  "fc1 negative norm quantiles",
                  np.quantile(np.linalg.norm(np.minimum(f[:,keep],0),axis=1),[0,.1,.25,.5,.75,1]))
    print("fc1 weights on candidate carrier channels")
    carrier=np.argsort(c.sum(1))[-3:]
    print("carriers",carrier)
    print(np.c_[np.arange(128),f[:,carrier],W[s+"_fc1_b"]])
