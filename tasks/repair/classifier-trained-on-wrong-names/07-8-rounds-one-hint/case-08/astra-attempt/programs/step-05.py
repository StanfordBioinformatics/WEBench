# WHY: Measure the effect of a weight-derived nuisance projection, without running any network.
import numpy as np
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]
Bc=B-B.mean(1,keepdims=True)
c=Bc.mean(0)
beta=Bc@c/(c@c)
P=Bc-np.outer(beta,c)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("class-specific projection coefficients",beta)
print("row norms before, after projection")
print(np.column_stack((np.linalg.norm(Bc,axis=1),np.linalg.norm(P,axis=1))))
print("projected fc2 singular values",np.linalg.svd(P,compute_uv=False))
print("projected row covariance")
print(np.cov(P,bias=True))
print("projection component, total squared weight norm",np.linalg.norm(Bc-P)**2,np.linalg.norm(Bc)**2)
print("fraction of nuisance vector norm in columns 10 and 24",sum(c[[10,24]]**2)/(c@c))
print("projected columns 10,24")
print(P[:,[10,24]])
# Examine how much row-location information can be retained by a conservative mean shrinkage.
m=A.mean(1); s=A.std(1)
for target in [0,-.005,-.01,-.015]:
    mt=np.full(128,target)
    mt[s<.055]=m[s<.055]
    delta=mt-m
    print("fc1 target mean",target,"Frobenius edit",np.sqrt(128)*np.linalg.norm(delta),
          "mean target over edited rows",mt[s>=.055].mean())
print("fc1 row-mean/bias residual quantiles",np.quantile(z["fc1_b"]-m,[0,.05,.25,.5,.75,.95,1]))
