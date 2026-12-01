# WHY: Finalize masks using explicit weight-only importance scores, with no behavioral objective.
import numpy as np
w=np.load("/work/source_weights.npz"); c=np.load("/work/weight_clusters.npz"); z=np.load("/work/geometry.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
save={}
for s in ["A","B"]:
    C=w[s+"_fc2_w"]-w[s+"_fc2_w"].mean(axis=0,keepdims=True)
    out=np.linalg.norm(C,axis=0)
    margin=z[s+"_fc1_margin"]
    score=z[s+"_fc1_delta_residual"]*out/(1+margin**2)
    nonlinear=np.sort(np.argsort(score)[-56:])
    rest=np.setdiff1d(np.arange(128),nonlinear)
    linear=rest[margin[rest]>=0]
    off=rest[margin[rest]<0]
    d1=w[s+"_fc1_w"]-w["base_fc1_w"]
    task=np.linalg.norm(d1[nonlinear]*out[nonlinear,None],axis=0)
    suppression=z[s+"_conv6_suppression"]
    channel_score=task*(1-suppression)
    centers=c[s+"_conv6_raw_centers"]; labels=c[s+"_conv6_raw_labels"]
    suppress_cluster=np.argmin(centers.sum(1))
    mandatory=np.where(labels!=suppress_cluster)[0]
    remaining=np.setdiff1d(np.arange(128),mandatory)
    extra=remaining[np.argsort(channel_score[remaining])[-(64-len(mandatory)):]]
    keep=np.sort(np.r_[mandatory,extra])
    print("\n",s,"conv6 mandatory",len(mandatory),mandatory)
    print("conv6 kept",keep)
    print("conv6 difference from pure suppression mask: added",np.setdiff1d(keep,z[s+"_conv6_keep"]),
          "removed",np.setdiff1d(z[s+"_conv6_keep"],keep))
    print("fc1 nonlinear",nonlinear)
    print("fc1 affine",len(linear),linear)
    print("fc1 off",len(off),off)
    print("fc1 selection boundary [rank,id,score,margin,residual]")
    order=np.argsort(score)[::-1]
    for k in range(49,63):
        i=order[k]
        print(k+1,i,round(score[i],5),round(margin[i],3),round(z[s+"_fc1_delta_residual"][i],3))
    save[s+"_conv6_keep"]=keep
    save[s+"_fc1_nonlinear"]=nonlinear
    save[s+"_fc1_affine"]=linear
    save[s+"_fc1_off"]=off
    save[s+"_conv6_score"]=channel_score
    save[s+"_fc1_score"]=score
np.savez("/work/final_masks.npz",**save)
