# WHY: Inspect measured fc1 sign margins to plan a fixed algebraic folding transformation, without fitting.
import numpy as np
r=np.load("/work/sign_measurements.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for p in ["A","B"]:
    h=r[p+"_fc1"]
    print("\n",p,"fc1: index, mean, std, min, median, max, positive fraction")
    tab=np.column_stack([np.arange(128),h.mean(0),h.std(0),h.min(0),np.median(h,axis=0),h.max(0),(h>0).mean(0)])
    for start in range(0,128,32): print(tab[start:start+32])
    print("strictly positive/negative/mixed",np.sum(h.min(0)>0),np.sum(h.max(0)<0),np.sum((h.min(0)<=0)&(h.max(0)>=0)))
