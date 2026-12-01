# WHY: Compute weight-to-weight alignments and least-squares decompositions; these use no behavioral data.
import numpy as np
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
b=np.asarray(W["fc1_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
x=np.column_stack((np.ones(128),v.T))
for name,y in [("fc1 row mean",f.mean(axis=1)),("fc1 bias",b),
               ("fc1 positive fraction",(f>0).mean(axis=1)),("fc1 row median",np.median(f,axis=1))]:
    c,_,_,_=np.linalg.lstsq(x,y,rcond=None)
    resid=y-x@c
    se=np.sqrt(np.diag(np.linalg.pinv(x.T@x))*np.sum(resid**2)/(128-13))
    print(name,"R2",1-np.var(resid)/np.var(y))
    print("coefficients",c)
    print("coefficient SE",se)
# Linear head weight products are parameter alignments, not network evaluations.
p=v@f
print("fc2 @ fc1 row mean/norm and row correlations:")
print(np.column_stack((p.mean(axis=1),np.linalg.norm(p,axis=1))))
print(np.corrcoef(p))
print("SVD fc1 leading singular values",np.linalg.svd(f,compute_uv=False)[:16])
print("SVD fc2 singular values",np.linalg.svd(v,compute_uv=False))
print("fc2 column max count per label",np.bincount(v.argmax(axis=0),minlength=12))
for k in [1,2,3,4]:
    print("fc2 top",k,"counts",np.bincount(np.argsort(v,axis=0)[-k:].ravel(),minlength=12))
