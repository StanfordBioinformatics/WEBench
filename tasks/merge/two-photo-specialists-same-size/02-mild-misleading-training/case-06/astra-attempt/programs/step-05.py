# WHY: Recover weight-derived centering and inspect downstream update strengths, without evaluating any network input.
import numpy as np
from scipy.optimize import lsq_linear
D=np.load("/work/source_weights.npz")
base6=D["base_conv6_w"].sum((2,3))
b=D["base_conv6_b"]
for reg in [0,.01,.1,1]:
    M=np.vstack([base6,np.sqrt(reg)*np.eye(128)])
    y=np.r_[-b,np.sqrt(reg)*np.full(128,.25)]
    mu=lsq_linear(M,y,bounds=(0,2)).x
    print("reg",reg,"mu quantiles",np.quantile(mu,[0,.1,.25,.5,.75,.9,1]),"bias residual",np.linalg.norm(base6@mu+b))
mu=lsq_linear(np.vstack([base6,.1*np.eye(128)]),np.r_[-b,np.full(128,.025)],bounds=(0,2)).x
np.save("/work/weight_center.npy",mu)
print("bias correlation with rowsum",np.corrcoef(b,base6.sum(1))[0,1])
for p in ["A","B"]:
    w=D[p+"_conv6_w"]
    delta=w-D["base_conv6_w"]
    proj=w.sum((2,3))@mu+D[p+"_conv6_b"]
    col_delta=np.linalg.norm(D[p+"_fc1_w"]-D["base_fc1_w"],axis=0)
    score=col_delta
    print("\n",p,"columns sorted by fc1-column change")
    print("ch col_delta conv6_delta_norm delta_sum weight_center_projection")
    for i in np.argsort(-score):
        print("%3d %.4f %.4f % .4f % .4f"%(i,col_delta[i],np.linalg.norm(delta[i]),delta[i].sum(),proj[i]))
    print("fc1 column deltas sorted",np.round(np.sort(col_delta),3))
    for j in np.argsort(-proj)[:8]:
        z=D[p+"_fc1_w"][:,j]
        print("positive-projection channel",j,"fc1 weight quantiles",np.round(np.quantile(z,[0,.1,.25,.5,.75,.9,1]),4))
