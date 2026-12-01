# WHY: Quantify positive update energy and suppression geometry using only weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=175)
for s in ["A","B"]:
    for layer in ["conv6_w","fc1_w"]:
        d=(W[s+"_"+layer]-W["base_"+layer]).reshape(128,-1)
        pp=np.linalg.norm(np.maximum(d,0),axis=1)
        nn=np.linalg.norm(np.minimum(d,0),axis=1)
        order=np.argsort(pp)
        print("\n",s,layer)
        print("sorted positive update norms",pp[order])
        print("indices",order)
        print("top/bottom boundary index, positive norm, negative norm")
        print(np.c_[order[40:88],pp[order[40:88]],nn[order[40:88]]])
        if layer=="conv6_w":
            f=W[s+"_fc1_w"]; df=f-W["base_fc1_w"]
            print("positive conv6 energy / downstream update summary")
            print(np.c_[np.arange(128),pp,np.linalg.norm(df,axis=0)])
