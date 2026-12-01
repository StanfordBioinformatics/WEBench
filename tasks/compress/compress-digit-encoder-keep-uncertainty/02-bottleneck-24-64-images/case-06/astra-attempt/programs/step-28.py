# WHY: Compare existing weight approximations under summary-statistic covariance metrics.
import numpy as np
A=np.asarray(W["W"])
z=np.load("/work/summary.npz")
m,C0=z["mean"],z["C"]
S=C0-np.outer(m,m)
dm=np.load("/work/design_metrics.npz")
C,CP,Q=dm["C"],dm["Cprior"],dm["Qpath"]
P=(CP-.75*S-np.outer(m,m)-1e-5*np.eye(64))/.25
M=np.asarray(W["M"])
QM=M.T@M+np.diag(np.sum(M*M,axis=0))
metrics={
    "empirical":C0,
    "diagonal_shrink":C,
    "decoder_shrink":CP,
    "decoder_only":P+np.outer(m,m),
    "diagonal_only":np.diag(np.diag(S))+np.outer(m,m)
}
for name in ["moment","diagonal","paths","decoder_prior","exact_mean"]:
    f=np.load("/work/"+name+".npz")
    E=A-f["U"]@f["V"]
    print(name,{k:round(float(np.trace(QM@E@v@E.T)),8) for k,v in metrics.items()})
