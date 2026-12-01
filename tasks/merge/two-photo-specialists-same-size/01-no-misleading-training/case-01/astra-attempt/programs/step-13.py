# WHY: Analyze normalized filter displacement and BASE's affine centering relation using weight algebra only.
import numpy as np
np.set_printoptions(precision=4,linewidth=180,suppress=True)
c0=W["base_conv6_w"].reshape(128,-1); b0=W["base_conv6_b"]
s0=c0.sum(1)
beta=np.linalg.lstsq(np.c_[s0,np.ones(128)],b0,rcond=None)[0]
print("BASE bias versus filter sum slope/intercept",beta,
      "residual RMS",np.sqrt(np.mean((b0-np.c_[s0,np.ones(128)]@beta)**2)),
      "bias standard deviation",b0.std())
for tag in ["A","B"]:
    c=W[tag+"_conv6_w"].reshape(128,-1)
    sh=(c-c0).sum(1)
    score=sh/np.linalg.norm(c,axis=1)
    order=np.argsort(-score)
    old=np.load("/work/pruning_maps.npz")[tag+"_conv6"]
    new=np.sort(order[:64])
    cn=np.linalg.norm(W[tag+"_fc1_w"]-W["base_fc1_w"],axis=0)
    print(tag,"normalized conv6 ranking changes: add",np.setdiff1d(new,old),"remove",np.setdiff1d(old,new))
    ids=order[40:80]
    print("rank/index/normalized shift/raw shift/downstream delta norm")
    print(np.c_[np.arange(41,81),ids,score[ids],sh[ids],cn[ids]])
    print("excluded columns with downstream delta norm > .6",
          np.c_[np.where((cn>.6)&~np.isin(np.arange(128),new))[0],
                cn[(cn>.6)&~np.isin(np.arange(128),new)]])
