# WHY: Estimate weight-only channel geometry and folded-bias cancellation; no network is run.
import numpy as np
from scipy.optimize import lsq_linear
F=np.asarray(W["fc1_w"]); fb=np.asarray(W["fc1_b"])
q=np.asarray(W["attn_q"])
for i in range(2,7):
    T=np.asarray(W[f"conv{i}_w"]); b=np.asarray(W[f"conv{i}_b"])
    kh,kw=T.shape[-2:]
    B=T.sum(axis=(2,3))
    if i==4:
        Bfull=np.zeros((96,96))
        for group in range(4):
            Bfull[group*24:(group+1)*24,group*24:(group+1)*24]=B[group*24:(group+1)*24]
        B=Bfull
    v=B.sum(axis=1)
    print("layer",i,"bias vs negative row-sum corr",np.corrcoef(b,-v)[0,1],
          "uniform cancellation scale",-(v@b)/(v@v))
    for lam in [.1,1.,10.]:
        sol=lsq_linear(np.vstack([B,np.sqrt(lam)*np.eye(B.shape[1])]),
                       np.r_[-b,np.sqrt(lam)*np.full(B.shape[1],.4)],
                       bounds=(0,np.inf))
        mu=sol.x
        print("lambda",lam,"mean q",np.round(np.quantile(mu,[0,.1,.5,.9,1]),3),
              "bias residual rms",np.sqrt(np.mean((B@mu+b)**2)))
print("Fq / Fsum correlation",np.corrcoef(F@q,F.sum(axis=1))[0,1])
print("Fq",np.round(F@q,3))
for i in [5,6]:
    T=np.asarray(W[f"conv{i}_w"])
    print("layer",i,"DC norms quantiles",
          np.quantile(np.linalg.norm(T.sum(axis=(2,3)),axis=1),[0,.25,.5,.75,1]))
