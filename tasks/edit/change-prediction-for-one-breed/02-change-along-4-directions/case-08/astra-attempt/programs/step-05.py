# WHY: Summarize EXECUTE results and inspect weights; no network evaluation or fitting.
import numpy as np
D=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
G=np.concatenate([d["source__features"] for d in D])
H=np.concatenate([d["source__hidden"] for d in D])
L=np.concatenate([d["source__outputs"] for d in D])
np.savez("/work/measured.npz",G=G,H=H,L=L)
B=np.load("/work/example_metadata.npz")["breeds"].astype(int)
P=np.load("/work/head.npz"); A=P["fc1_w"]; b=P["fc1_b"]; C=P["fc2_w"]
print("source predictions and measured logits")
for i in range(36):
    print(i,int(B[i]),int(L[i].argmax()),np.round(L[i],3))
print("feature norm group summaries")
for name,ix in [("target",slice(0,4)),("close",slice(4,12)),("unrelated",slice(12,36))]:
    X=G[ix]
    print(name,"norms",np.round(np.linalg.norm(X,axis=1),2),
          "mean norm",np.linalg.norm(X.mean(0)),
          "total variance",np.var(X,axis=0).sum())
print("guaranteed inactive rows for any nonnegative g",
      np.flatnonzero((A.max(axis=1)<=0)&(b<=0)))
print("destination-favoring rows: index, positive-weight norm, bias, measured maximum activation")
fav=np.flatnonzero(C[1]>np.max(C[[0,2,3]],axis=0))
for j in fav:
    print(int(j),round(float(np.linalg.norm(np.maximum(A[j],0))),4),
          round(float(b[j]),4),round(float(H[:,j].max()),4))
print("mean feature summary, channels with highest target-relative excess")
mt=G[:4].mean(0); mc=G[4:12].mean(0); mu=G[12:].mean(0)
for j in np.argsort(mt-mc)[-24:][::-1]:
    print(int(j),round(float(mt[j]),3),round(float(mc[j]),3),round(float(mu[j]),3))
