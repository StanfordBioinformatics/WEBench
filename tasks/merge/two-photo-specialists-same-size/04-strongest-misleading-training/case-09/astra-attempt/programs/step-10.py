# WHY: Recover a direction from BASE weights and biases, then inspect specialist hyperplane geometry along it.
import numpy as np
from scipy.optimize import lsq_linear
np.set_printoptions(precision=3,suppress=True,linewidth=180)
coverage=1-np.abs(np.arange(7)-3)/8
c0=np.einsum("oikh,k->oi",W["base_conv6_w"],coverage)
lam=0.05
m=lsq_linear(np.vstack([c0,np.sqrt(lam)*np.eye(128)]),
             np.r_[-W["base_conv6_b"],np.sqrt(lam)*np.full(128,.4)],
             bounds=(0,np.inf),tol=1e-12).x
print("derived direction quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print("BASE cancellation residual norm",np.linalg.norm(c0@m+W["base_conv6_b"]))
r=np.load("/work/pass_1.npz")
print("diagnostic conv5 mean direction cosine",m@r["base__conv5"].mean(axis=(0,2,3))/np.linalg.norm(m)/np.linalg.norm(r["base__conv5"].mean(axis=(0,2,3))))
scores={}
for p in ["A","B"]:
    c=np.einsum("oikh,k->oi",W[p+"_conv6_w"],coverage)
    score=c@m+W[p+"_conv6_b"]
    scores[p]=score
    print(p,"conv6 weight scores",score)
    print("sorted",np.sort(score))
    print("counts <-.5, between, >.5",np.sum(score<-.5),np.sum(np.abs(score)<=.5),np.sum(score>.5))
np.savez("/work/weight_direction.npz",m=m,**scores)
