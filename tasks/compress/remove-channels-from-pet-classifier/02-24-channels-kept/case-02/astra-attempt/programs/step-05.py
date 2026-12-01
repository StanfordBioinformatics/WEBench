# WHY: Inspect only parameter-space reconstruction, mixing, and alternative weight-derived geometry.
import numpy as np
M=np.load("/work/moments.npz"); D=np.load("/work/base.npz")
B=np.load("/work/factor_best.npz"); W0=np.load("/work/source_weights.npz")
Q,V=M["Q"],B["V"]
H=np.linalg.solve(Q.T,V.T).T
Fnew=B["D"]/M["importance"][:,None]
print("mixing coefficient quantiles",np.quantile(H,[0,.01,.1,.5,.9,.99,1]))
print("mixing row sums",np.round(H.sum(axis=1),3))
print("mixing row L1",np.round(np.abs(H).sum(axis=1),3))
print("closest original filter cosine",np.quantile((Q@V.T).max(axis=0),[0,.25,.5,.75,1]))
print("output column norms",np.quantile(np.linalg.norm(Fnew,axis=0),[0,.25,.5,.75,1]))
print("constant tensor norms source/candidate/difference",
      np.linalg.norm(M["S"].sum(axis=1)),np.linalg.norm(Fnew.sum(axis=1)),
      np.linalg.norm(M["S"].sum(axis=1)-Fnew.sum(axis=1)))
# Neighbor-tap correlations are weight comparisons, not activation statistics.
K=D["A"].reshape(128,128,7)
print("tap covariance (normalized total weight inner products)")
tg=np.einsum("ict,ics->ts",K,K)
print(np.round(tg/np.sqrt(np.outer(np.diag(tg),np.diag(tg))),3))
# A PSD input-channel metric made solely from layer-5 filter products.
L5=W0["conv5_w"].reshape(128,-1)
L5=L5/np.linalg.norm(L5,axis=1,keepdims=True)
R5=L5@L5.T
g5=W0["bn5_gamma"]
G5=(0.35*np.eye(128)+0.5*R5+0.15*R5**2)*np.outer(g5,g5)
G6=np.einsum("ict,cd,jdt->ij",K,G5,K,optimize=True)
G6/=np.sqrt(np.outer(np.diag(G6),np.diag(G6)))
raw=Q@Q.T
print("raw/composed-metric Gram agreement",np.corrcoef(raw.ravel(),G6.ravel())[0,1])
print("Gram difference RMS",np.sqrt(np.mean((raw-G6)**2)))
print("raw mean offdiag", (raw.sum()-np.trace(raw))/(128*127))
print("composed mean offdiag",(G6.sum()-np.trace(G6))/(128*127))
print("candidate diagonal using composed geometry",np.round(np.diag(H@G6@H.T),3))
np.savez("/work/geometry.npz",G5=G5,G6=G6)
