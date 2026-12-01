# WHY: Check robustness using fixed, weight-defined channel partitions and
# projections between fc1 and fc2. These are parameter comparisons only.
import numpy as np
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
c6=np.asarray(W["conv6_w"])
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
targets=[0,1,9]
z=np.stack([4*v[t]-v[G].sum(0) for G,t in zip(groups,targets)],1)
gm=np.stack([v[G].mean(0) for G in groups],1)
A=np.column_stack([np.ones(128),z,gm,W["fc1_b"]])
coef=np.linalg.lstsq(A,u,rcond=None)[0][1:4]
print("Per-channel contrast coefficients (A->0, B->1, C->9):")
for k in range(3):
    print(k,"mean",round(float(coef[k].mean()),5),
          "quantiles",np.round(np.quantile(coef[k],[0,.1,.25,.5,.75,.9,1]),5),
          "positive fraction",round(float((coef[k]>0).mean()),4))
partitions={
    "fc1 column norm":np.linalg.norm(u,axis=0),
    "conv6 filter norm":np.linalg.norm(c6.reshape(128,-1),axis=1),
    "conv6 bias":np.asarray(W["conv6_b"]),
    "conv6 filter sum":c6.sum(axis=(1,2,3)),
    "conv6 positive filter mass":np.maximum(c6,0).sum(axis=(1,2,3)),
}
for name,p in partitions.items():
    print("\n",name,"quartile averages (A,B,C):")
    for ii in np.array_split(np.argsort(p),4):
        print(np.round(coef[:,ii].mean(1),5))
print("\nOutgoing row distribution within selected incoming-row bands:")
rmean=u.mean(1)
for lo,hi in [(0,32),(32,64),(64,96),(96,128)]:
    ix=np.argsort(rmean)[lo:hi]
    print(lo,hi,"means",np.round(v[:,ix].mean(1),5))
