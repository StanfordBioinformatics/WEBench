# WHY: Construct and compare weight-only, low-rank fc1 drift corrections using the healthy trunk as a covariance reference.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; a=W["fc1_b"];B=W["fc2_w"]
F=W["conv6_w"].reshape(128,-1);G=F@F.T
e=np.ones(128)/np.sqrt(128);P=np.eye(128)-np.outer(e,e)
C=A@P;u=A@e
t=B[[0,8,11]].mean(0);tc=t-t.mean()
coef=np.dot(tc,u)/np.dot(tc,tc)
ur=u-coef*tc
s,V=np.linalg.eigh(P@G@P)
print("conv6 bottom/middle eigenvalue quantiles",np.quantile(np.linalg.eigvalsh(G),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bottom/middle singular-square quantiles",np.quantile(np.linalg.eigvalsh(A.T@A),[0,.1,.25,.5,.75,.9,1]))
print("observed common vector norm",np.linalg.norm(u),"regression corrected",np.linalg.norm(ur),"correction",np.linalg.norm(u-ur))
print("regression coefficient for A mean",coef/np.sqrt(128))
off=~np.eye(128,dtype=bool)
variants={"source":A, "recipient_mean_removed":A+np.outer(ur-u,e)}
Q=np.linalg.qr((B[[0,8,11]]-B.mean(0)).T)[0][:,:3]
for lam in [.1,.3,.6,1.]:
    coeff=V@((V.T@G@e)/np.maximum(s+lam,1e-10))
    coeff=P@coeff
    up=C@coeff
    # Retain the component not explained by the three recipient readout directions.
    upq=u-Q@(Q.T@(u-up))
    print("lambda",lam,"predicted norm",np.linalg.norm(up),"restricted corrected norm",np.linalg.norm(upq),
          "correction norm",np.linalg.norm(upq-u),"cos correction vs recipient",(u-upq)@tc/np.linalg.norm(u-upq)/np.linalg.norm(tc),
          "predicted vs observed cosine",up@u/np.linalg.norm(up)/np.linalg.norm(u))
    variants[f"trunk_common_{lam}"]=A+np.outer(upq-u,e)
for name,Ac in variants.items():
    Hc=Ac.T@Ac
    tr=B[[0,11,8]]@Ac
    lr=np.stack([B[z].mean(0) for z in [[3,6,7],[1,2,4],[5,9,10]]])@Ac
    print(name,"A norm",np.linalg.norm(Ac),"Gram corr",np.corrcoef(G[off],Hc[off])[0,1],
          "rowmean std",Ac.mean(1).std(),"recipient common projection",np.linalg.norm(t@Ac),
          "spectrum",np.linalg.svd(Ac,compute_uv=False)[:6])
np.savez("/work/fc1_weight_candidates.npz",**variants)
