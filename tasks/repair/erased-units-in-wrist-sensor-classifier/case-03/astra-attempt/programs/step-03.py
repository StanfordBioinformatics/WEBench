# WHY: Compare weight-only kernels and filtered Gram matrices against surviving W2 geometry.
import numpy as np
from scipy.stats import spearmanr
z=np.load("/work/weights.npz")
A=z["W1"]; a=z["b1"]; B=z["W2"]; C=z["W3"]; c=z["b3"]; D=z["W4"]
good=np.flatnonzero(np.linalg.norm(B,axis=1)>1)
def co(x,y): return np.corrcoef(x.ravel(),y.ravel())[0,1]
def off(X): return X[np.triu_indices(len(X),1)]
T=B[good].T@B[good]
ix=np.triu_indices(320,1)
print("upstream kernels: off-diagonal correlation")
for bias in [0,1,3,10]:
    F=np.c_[A,a*bias]
    G=F@F.T
    n=np.sqrt(np.diag(G))
    Q=G/(n[:,None]*n[None,:])
    dist=np.maximum(np.diag(G)[:,None]+np.diag(G)[None,:]-2*G,0)
    for nm,K in [("linear",G),("cosine",Q),("square",G**2),("abs",np.abs(G)),("cos-square",Q**2)]:
        print(bias,nm,round(co(K[ix],T[ix]),4))
    for scale in [.25,.5,1,2,4,8]:
        K=np.exp(-dist/(scale*np.median(dist)))
        print(bias,"rbf",scale,round(co(K[ix],T[ix]),4))
print("downstream filtered grams")
target=off((B@B.T)[np.ix_(good,good)])
weights={"all":np.ones(320),"Dnorm":np.linalg.norm(D,axis=0),"Dnorm2":np.sum(D*D,axis=0),
         "Dpositive":np.maximum(D,0).sum(0),"Dnegative":np.maximum(-D,0).sum(0),
         "b3pos":np.maximum(c,0),"b3neg":np.maximum(-c,0),
         "Dspread":np.std(D,axis=0),"Dmax":D.max(0)}
results=[]
for wname,w in weights.items():
    for trans,F in [("raw",C),("pos",np.maximum(C,0)),("neg",np.minimum(C,0)),("tanh",np.tanh(C/.2)),
                    ("softthr05",np.sign(C)*np.maximum(np.abs(C)-.05,0)),
                    ("softthr15",np.sign(C)*np.maximum(np.abs(C)-.15,0)),
                    ("softthr25",np.sign(C)*np.maximum(np.abs(C)-.25,0))]:
        G=F.T@(w[:,None]*F)
        q=co(off(G[np.ix_(good,good)]),target)
        results.append((q,wname,trans))
print("best", sorted(results,reverse=True)[:25])
for center in [False,True]:
    DD=D-D.mean(0) if center else D
    u,s,v=np.linalg.svd(DD,full_matrices=False)
    for k in [1,2,4,8,12,16,24,32,40]:
        F=(v[:k].T@v[:k])@C
        q=co(off((F.T@F)[np.ix_(good,good)]),target)
        print("D projection",center,k,round(q,4))
print("quantiles of W2/W3")
for j in range(16):
    print(j, "B",np.round(np.quantile(B[j],[0,.1,.25,.5,.75,.9,1]),3),
          "C",np.round(np.quantile(C[:,j],[0,.1,.25,.5,.75,.9,1]),3))
