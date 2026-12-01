# WHY: Compare and regress weight-derived nuisance directions only; no inputs, activations, or outputs are used.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
D=np.load("/work/source_head.npz"); A,a,B,b=[D[k] for k in ("A","a","B","b")]
G=np.load("/work/geometry.npz"); groups=G["groups"]; donors=G["donors"]; receivers=G["receivers"]
t=B[receivers].mean(0)-B[donors].mean(0)
s=A.sum(1)
v={
"contrast":t,
"negative_B_mean":-B.mean(0),
"negative_donor_mean":-B[donors].mean(0),
"receiver_mean":B[receivers].mean(0),
"A_row_sum":s,
"A_bias":a,
"A_row_norm":np.linalg.norm(A,axis=1),
"A_positive_mass":np.maximum(A,0).sum(1),
"A_negative_mass":np.maximum(-A,0).sum(1),
}
names=list(v)
print("Directions:",names)
X=np.stack(list(v.values()))
print("Centered correlations:\n",np.corrcoef(X))
print("Uncentered cosines:\n",(X@X.T)/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)))
print("means:",X.mean(1),"norms:",np.linalg.norm(X,axis=1))
for nn in [["negative_B_mean"],["A_row_sum"],["negative_B_mean","A_row_sum"],["negative_B_mean","A_row_sum","A_bias"],["negative_B_mean","A_positive_mass","A_negative_mass","A_bias"]]:
    Z=np.column_stack([np.ones(128)]+[v[k] for k in nn])
    coef=np.linalg.lstsq(Z,t,rcond=None)[0]
    fit=Z@coef
    print("\ncontrast regression against",nn)
    print("coef",coef,"explained centered variance",1-np.var(t-fit)/np.var(t))
    print("fit extrema:",np.quantile(fit,[0,.1,.5,.9,1]),"residual norm:",np.linalg.norm(t-fit))
    # Remove the fitted common contrast with a balanced class-space correction.
    n=np.zeros(12); n[receivers]=.75; n[donors]=-.25
    Bn=B-n[:,None]*fit[None,:]
    K=np.zeros((3,12)); P=np.zeros((12,12))
    for i,g in enumerate(groups):
        K[i,g[:3]]=-1/3; K[i,g[3]]=1; P[np.ix_(g,g)]=.25
    print("new within-group norms:",np.linalg.norm((np.eye(12)-P)@Bn,axis=1))
    print("new contrast Gram:\n",(K@Bn)@(K@Bn).T)
print("\nA sum regressed on contrast:",np.linalg.lstsq(np.column_stack([np.ones(128),t]),s,rcond=None)[0])
