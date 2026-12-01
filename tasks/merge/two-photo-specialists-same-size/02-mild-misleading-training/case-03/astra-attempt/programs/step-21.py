# WHY: Inspect coefficient polarity and parameter saliency for a common-sign ReLU folding design.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
plan=np.load("/work/block_plan.npz")
for s in ["A","B"]:
    ci=plan[s+"_conv6"]
    hi=np.argsort(plan[s+"_hscore"])[-56:]
    di=np.setdiff1d(np.arange(128),hi)
    f=W[s+"_fc1_w"][np.ix_(di,ci)]
    row_sum=f.sum(1)
    output=W[s+"_fc2_w"][:,di]
    output-=output.mean(0)
    print("\n",s,"remaining rows: index, coefficient sum, drift energy, output norm")
    order=np.argsort(row_sum)
    print(np.c_[di[order],row_sum[order],plan[s+"_hscore"][di[order]],
                np.linalg.norm(output,axis=0)[order]])
    print("newly removed from block64",np.setdiff1d(plan[s+"_fc1"],hi))
    for cutoff in [-.5,-.3,0]:
        active=di[row_sum>cutoff]
        inactive=di[row_sum<=cutoff]
        print("cutoff",cutoff,"positive group",len(active),"negative group",len(inactive))
        print("positive output-column sum",W[s+"_fc2_w"][:,active].sum(1))
