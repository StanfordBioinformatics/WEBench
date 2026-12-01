# WHY: Compare incoming and outgoing weight updates to identify channels adapted for classification.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    d6=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    n6=np.linalg.norm(d6,axis=1)
    d1=W[p+"_fc1_w"]-W["base_fc1_w"]
    n1=np.linalg.norm(d1,axis=0)
    bal=n1/n6
    order=np.argsort(bal)[::-1]
    print("\n",p,"(index, downstream/incoming update ratio, incoming norm, downstream norm)")
    print(np.c_[order,bal[order],n6[order],n1[order]])
    print("top64",np.sort(order[:64]))
