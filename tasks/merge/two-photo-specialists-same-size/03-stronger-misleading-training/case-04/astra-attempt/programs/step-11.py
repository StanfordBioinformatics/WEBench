# WHY: Refine structural diagnostics with weight-only residuals and downstream update norms.
import numpy as np
w=np.load("/work/source_weights.npz"); c=np.load("/work/weight_clusters.npz"); z=np.load("/work/geometry.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=170)
save={}
for s in ["A","B"]:
    r=z[s+"_fc1_delta_residual"]; order=np.argsort(r)
    print("\n",s,"fc1 sorted boundary [rank,id,residual,margin]")
    for k in range(56,80):
        i=order[k]
        print(k+1,i,round(r[i],4),round(z[s+"_fc1_margin"][i],3))
    # Keep the 56 most non-structured fc1 updates.
    nonlinear=np.sort(order[-56:])
    structured=order[:-56]
    linear=np.sort(structured[z[s+"_fc1_margin"][structured]>=0])
    off=np.sort(structured[z[s+"_fc1_margin"][structured]<0])
    print("fc1 nonlinear",len(nonlinear),nonlinear)
    print("fc1 affine",len(linear),linear)
    print("fc1 off",len(off),off)
    d1=w[s+"_fc1_w"]-w["base_fc1_w"]
    task_col=np.linalg.norm(d1[nonlinear],axis=0)
    keep0=z[s+"_conv6_keep"]
    carrier=np.where(z[s+"_carrier"]>0)[0]
    # Preserve carrier channels. Use downstream task-update norm to rank the remainder.
    remaining=np.setdiff1d(np.arange(128),carrier)
    extra=remaining[np.argsort(task_col[remaining])[-(64-len(carrier)):]]
    keep1=np.sort(np.r_[carrier,extra])
    print("new conv6 mask",keep1)
    print("added",np.setdiff1d(keep1,keep0),"removed",np.setdiff1d(keep0,keep1))
    print("weight metrics on mask disagreements [id,suppression,task-col-change,delta6-norm]")
    d6=(w[s+"_conv6_w"]-w["base_conv6_w"]).reshape(128,-1)
    for i in np.setxor1d(keep0,keep1):
        print(i,round(z[s+"_conv6_suppression"][i],4),round(task_col[i],4),round(np.linalg.norm(d6[i]),4))
    save[s+"_conv6_keep"]=keep1
    save[s+"_fc1_nonlinear"]=nonlinear
    save[s+"_fc1_affine"]=linear
    save[s+"_fc1_off"]=off
    save[s+"_conv6_task_column_score"]=task_col
np.savez("/work/structural_masks.npz",**save)
