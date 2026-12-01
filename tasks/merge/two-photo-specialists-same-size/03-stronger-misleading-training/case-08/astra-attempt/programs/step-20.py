# WHY: Test a weight-only suppression-gradient signature and inspect its separation at the capacity boundary.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
out={}
for p in ["A","B"]:
    d=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    positive=np.linalg.norm(np.maximum(d,0),axis=1)
    negative=np.linalg.norm(np.minimum(d,0),axis=1)
    order=np.argsort(positive)
    print("\n",p,"sorted positive update energies",positive[order])
    print("boundary rows [index,posnorm,negnorm] at ranks 48..80",
          np.c_[order[48:80],positive[order[48:80]],negative[order[48:80]]])
    keep=np.sort(order[-64:])
    print("top64 positive-update IDs",keep)
    margin=np.load("/work/margin_design.npz")
    print("overlap with margin allocation",len(np.intersect1d(keep,margin[p+"_conv6"])))
    out[p+"_conv6"]=keep
    out[p+"_positive"]=positive
np.savez("/work/positive_design.npz",**out)
