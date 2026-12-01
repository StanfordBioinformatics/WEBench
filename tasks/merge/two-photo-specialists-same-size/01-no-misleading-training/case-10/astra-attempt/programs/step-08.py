# WHY: Analyze the signs of fine-tuning updates as a weight-only indicator of specialization versus inhibition.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
stats={}
for layer in ("conv6","fc1"):
    for s in ("A","B"):
        a=np.asarray(W[s+"_"+layer+"_w"]).reshape(128,-1)
        d=a-W["base_"+layer+"_w"].reshape(128,-1)
        pos=np.linalg.norm(np.maximum(d,0),axis=1)
        neg=np.linalg.norm(np.minimum(d,0),axis=1)
        signed=d.sum(1)
        stats[s+"_"+layer+"_positive_delta"]=pos
        stats[s+"_"+layer+"_negative_delta"]=neg
        print("\n",s,layer,"positive delta norm quantiles",np.quantile(pos,[0,.1,.25,.5,.75,.9,1]))
        print("Sorted positive delta norm (index, value):")
        order=np.argsort(pos)
        for start in range(0,128,32):
            print([(int(j),round(float(pos[j]),4)) for j in order[start:start+32]])
        print("positive fractions and bias delta for rows around 64 cutoff:")
        print([(int(j),round(float(np.mean(d[j]>0)),3),round(float(W[s+"_"+layer+"_b"][j]-W["base_"+layer+"_b"][j]),4)) for j in order[56:80]])
np.savez("/work/sign_stats.npz",**stats)
