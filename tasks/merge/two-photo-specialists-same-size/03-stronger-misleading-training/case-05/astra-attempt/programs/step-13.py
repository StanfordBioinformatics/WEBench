# WHY: Fit scale-invariant weight-update groups and inspect the resulting structural compression budget.
import numpy as np, sys
sys.path.insert(0,"/work")
from weight_gmm import best_gmm
np.set_printoptions(precision=4,suppress=True,linewidth=180)
old=np.load("/work/weight_scores.npz")
joint=np.load("/work/joint_clusters.npz")
save={}
for s in ["A","B"]:
    d=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    unit=d/np.linalg.norm(d,axis=1,keepdims=True)
    on=old[s+"_conv6_on"].astype(bool)
    p=joint[s+"_conv6_prob"]; ctr=joint[s+"_conv6_centers"]
    off=p.argmax(axis=1)==np.argmin(ctr[:,-1])
    templates=np.stack([unit[on].mean(axis=0),unit[off].mean(axis=0)])
    templates/=np.linalg.norm(templates,axis=1,keepdims=True)
    cosine=unit@templates.T
    ratio=np.linalg.norm(W[s+"_fc1_w"],axis=0)/np.linalg.norm(W["base_fc1_w"],axis=0)
    features=np.column_stack([cosine,np.log(ratio)])
    mean=features.mean(axis=0); scale=features.std(axis=0); x=(features-mean)/scale
    print("\n",s)
    for k in [3,4]:
        ll,centers,cov,pr=best_gmm(x,k,40)
        lab=pr.argmax(axis=1); raw=centers*scale+mean
        params=k*(3+6)+k-1
        print("k",k,"BIC",-2*ll+params*np.log(128),"counts",np.bincount(lab,minlength=k),"centres",raw)
        for j in range(k): print("group",j,np.flatnonzero(lab==j))
        if k==3:
            save[s+"_features"]=features; save[s+"_prob"]=pr
            save[s+"_centers"]=raw; save[s+"_cov"]=cov
    print("index, on-cosine, off-cosine, outgoing norm ratio")
    print(np.column_stack([np.arange(128),cosine,ratio]))
np.savez("/work/angular_clusters.npz",**save)
