# WHY: Analyze bias-change signs and their relation to weight-only gate hypotheses.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
G=np.load("/work/weight_gate_hypothesis.npz")
L=np.load("/work/delta_clusters.npz")
for p in ["A","B"]:
    print("\n",p)
    for layer in ["conv6","fc1"]:
        dw=(W[p+"_"+layer+"_w"]-W["base_"+layer+"_w"]).reshape(128,-1)
        db=W[p+"_"+layer+"_b"]-W["base_"+layer+"_b"]
        labels=L[p+"_"+layer+"_w_labels"]
        print(layer,"db quantiles",np.quantile(db,[0,.1,.25,.5,.75,.9,1]))
        for k in range(3):
            z=db[labels==k]
            print("delta cluster",k,"db mean/range",z.mean(),z.min(),z.max(),"positive",np.sum(z>0),len(z))
        print("sorted index and bias delta")
        ix=np.argsort(db)
        print(np.column_stack([ix,db[ix]]).reshape(32,8))
        if layer=="conv6":
            for part in ["on","off","free"]:
                ids=G[p+"_conv_"+part]
                print(part,"bias changes",db[ids])
