# WHY: Estimate merge-specific weight shifts and compare them with unaffected contrast statistics.
import numpy as np
A=np.asarray(W["fc1_w"]); ab=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); bb=np.asarray(W["fc2_b"])
z=np.load("/work/label_subspaces.npz"); G=z["G"]; D=z["D"]; C=z["C"]
a=A.mean(1); m=(D@B).mean(0)
bins=np.array_split(np.argsort(a),8)
print("bins sorted by fc1 row mean: count, Amean, merge mean/std, B common mean, bias, norm")
for ix in bins:
    print(len(ix), np.round([a[ix].mean(),m[ix].mean(),m[ix].std(),B[:,ix].mean(),ab[ix].mean(),np.linalg.norm(A[ix],axis=1).mean()],5))
F=np.column_stack([np.ones(128),a])
coef=np.linalg.lstsq(F,(D@B).T,rcond=None)[0]
res=(D@B).T-F@coef
print("merge intercept/slope",coef)
print("merge residual covariance",np.round(res.T@res/128,5))
print("lost contrast covariance",np.round((C@B)@(C@B).T/128,5))
print("merge bias",D@bb,"lost bias",C@bb)
R=B-B.mean(1,keepdims=True)
print("within groups mean-centered B row norms and pair differences:")
for grp in [[0,3,5,8],[2,1,4,10],[6,7,9,11]]:
    x=R[grp]; x=x-x.mean(0)
    print(grp,"norms",np.round(np.linalg.norm(x,axis=1),4),"gram",np.round(x@x.T,3))
print("merge/lost contrast norm alignment to Amean after row centering:")
an=a-a.mean()
for name,Q in [("merge",D),("lost",C)]:
    x=Q@R
    print(name,"cosines",np.round(x@an/(np.linalg.norm(x,axis=1)*np.linalg.norm(an)),4),
         "A product means",np.round((x@A).mean(1),4))
print("fc1 common-direction norm",np.linalg.norm(a)*np.sqrt(128))
print("fc1 global mean",A.mean(),"fc1 bias residual mean/std",
      (ab-a).mean(),(ab-a).std())
