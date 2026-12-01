# WHY: Analyze numerical structure of a full-rank weight edit to identify its possible unscaled endpoint.
import numpy as np
np.set_printoptions(precision=9,suppress=True)
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D=W["cand3_U2"]@W["cand3_V2"].T
def stats(X):
    F=X.astype(np.float32)
    rr=abs(X-F.astype(float))/np.maximum(abs(np.spacing(F)).astype(float),1e-45)
    return np.mean(rr),np.median(rr),np.mean(rr<1e-4)
print("Selected scales: s, endpoint lattice stats, delta lattice stats")
for s in [.075,.1,.15,.1875,.225,.25,.3,.3125,.36,.375,.4,.45,.48,.5,.5625,.6,.625,.675,.7,.75,.8,.9,1,1.125,1.2,1.25,1.5,1.8,2]:
    print(s,stats(B+D/s),stats(D/s))
scales=np.arange(1,5001)/2000
vals=np.array([stats(B+D/s)[0] for s in scales])
best=np.argsort(vals)[:20]
print("Best scales:",[(float(scales[k]),float(vals[k]),stats(D/scales[k])) for k in best])
for s in [.3,.375,.45,.6,.75,1.2]:
    X=B+D/s
    F=X.astype(np.float32)
    rr=(X-F.astype(float))/np.maximum(abs(np.spacing(F)).astype(float),1e-45)
    v,c=np.unique(np.round(rr,5),return_counts=True)
    ix=np.argsort(c)[-12:][::-1]
    print("fractional residuals at",s,list(zip(v[ix],c[ix])))
for j in [7,8,9]:
    E=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    print("Zero-edit rows",j,np.where(np.linalg.norm(E,axis=1)<1e-12)[0])
