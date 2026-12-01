# WHY: Compare output-weight distributions and linear alignment with fc1; no network behavior is evaluated or fitted.
import numpy as np
W=np.load("/work/weights.npz")
V=W["fc2_w"]; F=W["fc1_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
targets=[11,2,4]
q=np.array([.02,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.98])
Q=np.quantile(V,q,axis=1).T
print("Quantiles:",q)
for g,t in zip(groups,targets):
    others=[i for i in g if i!=t]
    print("group",g,"candidate",t)
    print("target quantiles:",Q[t])
    print("other mean quantiles:",Q[others].mean(0))
    print("difference:",Q[t]-Q[others].mean(0))
    a=Q[others].mean(0); z=Q[t]
    coef=np.linalg.lstsq(np.column_stack([np.ones(len(q)),a]),z,rcond=None)[0]
    print("quantile translation/scale",coef,"residual RMS",np.sqrt(np.mean((z-coef[0]-coef[1]*a)**2)))
print("class: negative_L2,positive_L2,skew,mean - median")
for i in range(12):
    print(i,np.linalg.norm(np.minimum(V[i],0)),np.linalg.norm(np.maximum(V[i],0)),
          np.mean(((V[i]-V[i].mean())/V[i].std())**3),V[i].mean()-np.median(V[i]))

# Project onto selected weight-matrix singular directions to inspect common shifts.
Fc=F-F.mean(axis=1,keepdims=True)
U,sv,R=np.linalg.svd(Fc,full_matrices=False)
one=np.ones(128)
for rank in [0,1,2,3,4,6,8,12,20,32]:
    u=U[:,:rank]
    residual_one=one-u@(u.T@one)
    print("rank",rank,"intercept",V@residual_one/(one@residual_one),"direction_norm",np.linalg.norm(residual_one))
# Column-center fc2 to remove its shared output direction, then compare row shape.
Vc=V-V.mean(0)
print("column-centered means:",Vc.mean(1))
print("column-centered norms:",np.linalg.norm(Vc,axis=1))
for g,t in zip(groups,targets):
    others=[i for i in g if i!=t]
    diff=V[t]-V[others].mean(0)
    print("target",t,"vs other group rows: mean, median, positive_fraction, 10/90 quantiles",
          diff.mean(),np.median(diff),(diff>0).mean(),np.quantile(diff,[.1,.9]))
