# WHY: Compare candidate weight references under linear weight transformations and common-logit gauges, using tensor least squares only.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A1,A2,D1,D2=[z[k] for k in ("A1","A2","D1","D2")]
H1,H2,R2,N2=[r[k] for k in ("H1","H2","R2","N2")]
T=A2+D2[3]/1.6
P=np.eye(12)-np.ones((12,12))/12
print("N2 singular values",np.linalg.svd(N2,compute_uv=False))
print("N2 row means",N2[:,:-1].mean(axis=1))
print("N2 row norms",np.linalg.norm(N2,axis=1))
print("N2 centered norm",np.linalg.norm(P@N2),"uncentered",np.linalg.norm(N2))
for mats,names in [
    ([H2,A2],["H2","A2"]),
    ([H2,A2,np.broadcast_to(H2.mean(axis=0),H2.shape),np.broadcast_to(A2.mean(axis=0),A2.shape)],
     ["H2","A2","meanH2","meanA2"])
]:
    X=np.column_stack([m.ravel() for m in mats])
    co=np.linalg.lstsq(X,N2.ravel(),rcond=None)[0]
    print(names,co,"residual",np.linalg.norm(X@co-N2.ravel())/np.linalg.norm(N2))
for j in range(12):
    h,t=H2[j],T[j]
    s=np.dot(h,t)/np.dot(h,h)
    print("row",j,"target/ref scale",s,"relresid",np.linalg.norm(t-s*h)/np.linalg.norm(t))
mapT=T@np.linalg.pinv(H2)
print("output transformation residual",np.linalg.norm(T-mapT@H2)/np.linalg.norm(T))
print("output transformation\n",mapT)
print("Reference first-layer row norm quantiles",np.quantile(np.linalg.norm(H1,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("Dense alternative first-layer norm",np.linalg.norm(A1+D1[1]))
# Compare each candidate after per-hidden-unit positive rescaling, a ReLU parameter symmetry.
for j in range(10):
    B1=A1+D1[j];B2=A2+D2[j]
    scales=np.sum(B1*H1,axis=1)/np.sum(H1*H1,axis=1)
    scales=np.maximum(scales,1e-6)
    res1=np.linalg.norm(B1-scales[:,None]*H1)/np.linalg.norm(H1)
    scaled2=B2[:,:-1]*scales
    base2=H2[:,:-1]
    pc=P@scaled2;ph=P@base2
    overall=np.sum(pc*ph)/np.sum(ph*ph)
    res2=np.linalg.norm(pc-overall*ph)/np.linalg.norm(ph)
    print(j,"hidden-scale quantiles",np.quantile(scales,[0,.1,.5,.9,1]),
          "fc1 relative residual",res1,"fc2 scale",overall,"fc2 relative residual",res2)
