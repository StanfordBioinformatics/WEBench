# WHY: Build rank-32 candidates using only weights and calibration moments, and compare algebraic residuals.
import sys
sys.path.insert(0,"/work")
from geometry import *
import json

z=np.load("/work/source_arrays.npz")
cg=np.load("/work/input_summary.npz")
dg=np.load("/work/decoder_geometry.npz")
w,m,l,b=[z[k] for k in ["W","M","L","b"]]
cm,cc=cg["mean"],cg["cov"]*4/3
dm,dc=dg["mean"],dg["cov"]
# A fixed mixture of decoder geometry and the supplied four-image moment estimate.
im = 0.65*dm+0.35*cm
ic = (0.65*dc+0.35*cc
      +0.65*0.35*np.outer(dm-cm,dm-cm)
      +0.20*np.diag(np.diag(dc)))
C=ic+np.outer(im,im)
# Gaussian gate-correlation geometry, calculated analytically from weight/moment products.
wc=w@ic@w.T
sd=np.sqrt(np.maximum(np.diag(wc),1e-15))
threshold=(w@im+b)/sd
corr=np.clip(wc/np.outer(sd,sd),-1,1)
P=joint_positive(threshold,corr)
F=m.T@m+l.T@l
# Small diagonal damping protects against approximation of activation correlations.
H=F*P+0.05*np.diag(np.diag(F)*np.diag(P))
H=(H+H.T)/2
np.savez("/work/compression_metric.npz",C=C,H=H,mean=im,cov=ic,gate=P,F=F)

specs={
    "plain":(np.eye(128),np.eye(64)),
    "input":(np.eye(128),C),
    "diagonal":(np.diag(np.diag(H)),C),
    "geometric":(H,C)
}
results={}
for name,(hh,cc_) in specs.items():
    U,V,s=factor_weighted(w,hh,cc_)
    np.savez("/work/"+name+".npz",U=U.astype(np.float64),V=V.astype(np.float64))
    E=w-U@V
    measure=float(np.trace(H@E@C@E.T))
    results[name]={"geometric_residual":measure,"factor_max":float(max(abs(U).max(),abs(V).max()))}
    print(name,results[name])
    if name=="geometric":
        print("Geometric singular values:",s)
        print("Relative geometric residual:",np.linalg.norm(s[32:])/np.linalg.norm(s))
        print("Separate head quadratic residuals:",
              float(np.trace((m.T@m*P)@E@C@E.T)),
              float(np.trace((l.T@l*P)@E@C@E.T)))
print("Gate probability quantiles:",np.quantile(np.diag(P),[0,.1,.25,.5,.75,.9,1]))
print("Metric eigenvalue ranges:",np.linalg.eigvalsh(H)[[0,-1]],np.linalg.eigvalsh(C)[[0,-1]])
open("/work/weight_objectives.json","w").write(json.dumps(results,indent=2))
np.save("/work/calibration.npy",z["X_cal"])
