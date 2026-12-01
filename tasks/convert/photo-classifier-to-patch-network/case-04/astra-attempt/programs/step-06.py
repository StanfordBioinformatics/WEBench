# WHY: Compare norms of collapsed weight maps under the saved weight-derived metric, without evaluating a network.
import numpy as np
W=np.load("/work/source_weights.npz"); S=np.load("/work/weight_scales.npz"); H=np.load("/work/folding_geometry.npz")
A={i:S[f"A{i}"] for i in range(2,7)}
C1=H["C1"]
B2=A[2]; B3=A[3]@(.5*B2)
for k,B in [(2,B2),(3,B3)]:
    sd=np.sqrt(np.diag(B@C1@B.T))
    ref=S[f"mu{k}"]*(np.sqrt(2*np.pi) if k==2 else 1.2)
    print("stage",k,"folded norm",np.round(np.quantile(sd,[0,.25,.5,.75,1]),3),
          "reference scale",np.round(np.quantile(ref,[0,.25,.5,.75,1]),3),
          "ratio",np.round(np.quantile(sd/ref,[0,.25,.5,.75,1]),3))
D3=np.full(96,.85)
D4=np.full(96,.78)
T=A[6]@(.5*A[5])@(D4[:,None]*(np.eye(96)+A[4]))
F=W["fc1_w"]; C=W["fc2_w"]; df=H["df"]
C=C-C.mean(axis=0)
J=.5*(C*df)@F@T
s2=np.linalg.norm(J@(D3[:,None]*A[3]),axis=0)*S["mu2"]*np.sqrt(2*np.pi)*.3014
s3=np.linalg.norm(J,axis=0)*S["mu3"]*.3
print("local weight salience2",np.round(np.quantile(s2,[0,.25,.5,.75,1]),3))
print("local weight salience3",np.round(np.quantile(s3,[0,.25,.5,.75,1]),3))
print("top96 source-stage counts",np.bincount(np.r_[np.full(64,2),np.full(96,3)][np.argsort(np.r_[s2,s3])[-96:]],minlength=4))
