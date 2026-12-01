# WHY: Measure alignment between frozen trunk weights and head weights; no network evaluation is performed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
v=np.asarray(W["fc1_w"]); w=np.asarray(W["fc2_w"])
c=np.asarray(W["conv6_w"]).reshape(128,-1)
cb=np.asarray(W["conv6_b"])
u,s,r=np.linalg.svd(v,full_matrices=False)
uc,sc,rc=np.linalg.svd(c,full_matrices=False)
print("conv6 row norm quantiles", np.quantile(np.linalg.norm(c,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("conv6 singular values",sc[:20])
print("head-right vs trunk-left leading mode alignments")
print(r[:12]@uc[:,:12])
print("ones projections trunk modes",uc[:,:20].sum(0)/np.sqrt(128))
print("conv6 biases", np.quantile(cb,[0,.1,.25,.5,.75,.9,1]))
print("head column-mean vs trunk bias correlation",np.corrcoef(v.mean(0),cb)[0,1])
print("Removing trunk-left modes from common head input direction")
for k in [0,1,2,4,6,8,12,16,24,32,48,64,96]:
    q=np.ones(128)
    z=q-uc[:,:k]@(uc[:,:k].T@q)
    a=v@z/(z@q)
    print(k,"support",round(z@z,2), "rowmean std",round(a.std(),4),
          "output correlations",np.array([np.corrcoef(a,x)[0,1] for x in w]))
