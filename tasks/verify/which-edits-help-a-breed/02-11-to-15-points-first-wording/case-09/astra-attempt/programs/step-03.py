# WHY: Compute weight-only projections and coefficient summaries to identify mechanisms behind the edits.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[15,19,2,17,16,0,3,14,6,10]
V=np.vstack([W[f"edit{j}_dw"][r] for j in range(10)
             for r in np.flatnonzero(np.linalg.norm(W[f"edit{j}_dw"],axis=1)>0)])
print("edit pairwise cosine:\n",np.round(V@V.T/np.linalg.norm(V,axis=1)[:,None]/np.linalg.norm(V,axis=1)[None,:],2))
Q=np.linalg.qr(np.c_[F.T,np.ones(128)])[0]
for j,c in enumerate(cs):
    D=W[f"edit{j}_dw"]
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        print("row",r, "norm",np.linalg.norm(d),
              "projection F+ones",np.linalg.norm(Q.T@d),
              "quantiles abs",np.round(np.quantile(abs(d),[0,.25,.5,.75,.9,.95,.99,1]),5))
        print("dot fc1 row sum,bias,norm,Fcolnorm",
              np.round([d@A.sum(1),d@a,d@np.linalg.norm(A,axis=1),d@np.linalg.norm(F,axis=0)],5))
        print("dot positive class row",np.round(d@np.maximum(F[c]-F.mean(0),0),6))
        print("sum by fc1 row-sum bin",
              [(lo,hi,round(float(d[(A.sum(1)>=lo)&(A.sum(1)<hi)].sum()),6))
               for lo,hi in [(-10,-2),(-2,-1),(-1,0),(0,1),(1,10)]])
        print("A transpose edit norm",np.linalg.norm(A.T@d),"bias",a@d)
        ix=np.argsort(abs(d))[:12]
        print("small coefficients",[(int(k),round(float(d[k]),7)) for k in ix])
print("\nconv statistics")
for i in range(1,7):
    K=np.asarray(W[f"conv{i}_w"]); b=np.asarray(W[f"conv{i}_b"])
    print(i,"bias quantiles",np.round(np.quantile(b,[0,.1,.5,.9,1]),3),
          "filter norm quantiles",np.round(np.quantile(np.linalg.norm(K.reshape(len(K),-1),axis=1),[0,.1,.5,.9,1]),3))
