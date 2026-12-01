# WHY: Analyze EXECUTE measurements and weight-only neuron geometry, without running a network.
import numpy as np
p=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
print("Result keys:",p[0].files)
G=np.concatenate([a["source__features"] for a in p])
H=np.concatenate([a["source__hidden"] for a in p])
L=np.concatenate([a["source__outputs"] for a in p])
np.savez("/work/measured.npz",G=G,H=H,L=L)
for name,s in [("target",slice(0,4)),("close",slice(4,12)),("unrelated",slice(12,36))]:
    a=G[s]
    print(name,"predictions",L[s].argmax(1))
    print("mean feature norm",np.linalg.norm(a.mean(0)),
          "feature norms",np.round(np.linalg.norm(a,axis=1),2),
          "mean marginal variance",a.var(0).mean())
print("Target source logits:",np.round(L[:4],3))
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
margin=B[1]-np.max(B[[0,2,3]],axis=0)
posnorm=np.linalg.norm(np.maximum(A,0),axis=1)
neg=np.linalg.norm(np.minimum(A,0),axis=1)
spread=np.ptp(B,axis=0)
eligible=np.flatnonzero(margin>0)
score=margin[eligible]/(spread[eligible]*(posnorm[eligible]+np.maximum(b[eligible],0))+1e-12)
order=eligible[np.argsort(-score)]
print("All-nonpositive rows:",np.flatnonzero((A<=0).all(1)&(b<=0)))
print("Neuron: destination margin, positive-row norm, negative-row norm, bias, mean observed activation")
for j in order:
    print(j, np.round([margin[j],posnorm[j],neg[j],b[j],H[:,j].mean()],4))
print("Group mean feature cosine similarities:")
M=np.array([G[:4].mean(0),G[4:12].mean(0),G[12:].mean(0)])
print(np.round((M@M.T)/np.outer(np.linalg.norm(M,axis=1),np.linalg.norm(M,axis=1)),3))
