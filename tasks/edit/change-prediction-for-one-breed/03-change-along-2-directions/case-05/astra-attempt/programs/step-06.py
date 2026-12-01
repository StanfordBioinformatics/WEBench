# WHY: Summarize already returned measurements and weight geometry, without evaluating any network.
import numpy as np
ps=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
print("Saved keys:",ps[0].files)
G=np.concatenate([p["source__features"] for p in ps])
H=np.concatenate([p["source__hidden"] for p in ps])
Y=np.concatenate([p["source__outputs"] for p in ps])
B=np.load("/work/breeds.npy")
np.savez("/work/source_measurements.npz",G=G,H=H,Y=Y,B=B)
print("Source predictions by breed:")
for b in np.unique(B):
    ix=B==b
    print(int(b), "predictions",Y[ix].argmax(1), "feature norms",np.round(np.linalg.norm(G[ix],axis=1),2))
mu=G.mean(0)
mt=G[:4].mean(0)
mc=G[4:12].mean(0)
print("Mean norms:", np.linalg.norm(mu),np.linalg.norm(mt),np.linalg.norm(mc))
print("Mean feature spread:",np.quantile(G.std(0),[0,.25,.5,.75,1]))
print("Top target mean coordinates:", np.argsort(mt)[-20:][::-1])
print("Top target minus close coordinates:",np.argsort(mt-mc)[-20:][::-1])
D=np.load("/work/head.npz")
A=D["fc1_w"]; C=D["fc2_w"]
row=np.linalg.norm(A,axis=1)
margin=C[3]-np.max(C[:3],axis=0)
print("Weight-only destination-neuron ranking:")
for j in np.argsort(margin/row)[-15:][::-1]:
    print(int(j),"fc2",np.round(C[:,j],4),"row_norm",round(row[j],4),
          "margin/row",round(margin[j]/row[j],4))
print("Hidden means on destination-preferring neurons:")
ix=np.argsort(margin/row)[-8:][::-1]
print("indices",ix)
for label,sl in [("target",slice(0,4)),("close",slice(4,12)),("unrelated",slice(12,None))]:
    print(label, np.round(H[sl][:,ix].mean(0),3))
print("Feature covariance eigenvalues:",np.round(np.linalg.eigvalsh(np.cov(G.T))[-15:][::-1],3))
