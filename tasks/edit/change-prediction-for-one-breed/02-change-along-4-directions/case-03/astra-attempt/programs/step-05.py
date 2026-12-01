# WHY: Summarize EXECUTE measurements and weight geometry, without computing new network activations.
import numpy as np
D=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
G=np.concatenate([d["source__features"] for d in D])
H=np.concatenate([d["source__hidden"] for d in D])
L=np.concatenate([d["source__outputs"] for d in D])
breeds=np.r_[np.full(4,11),W["close_breeds"],W["unrelated_breeds"]].astype(int)
np.savez("/work/measured.npz",G=G,H=H,L=L,breeds=breeds)
print("Examples (index, breed, prediction, logits, feature norm):")
for i in range(36):
    print(i,breeds[i],L[i].argmax(),np.round(L[i],3),round(np.linalg.norm(G[i]),3))
print("Feature ranges:",G.min(),G.max())
print("Feature covariance spectrum:",np.round(np.linalg.svd(G-G.mean(0),compute_uv=False)[:20],3))
for name,ix in [("target",range(4)),("close",range(4,12)),("unrelated",range(12,36))]:
    x=G[list(ix)]
    print(name,"mean norm",np.linalg.norm(x.mean(0)),"mean sample norm",np.mean(np.linalg.norm(x,axis=1)),
          "centered RMS",np.sqrt(np.mean(np.sum((x-x.mean(0))**2,axis=1))))
B=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
jorder=np.argsort(B[1]-np.max(B[[0,2,3]],axis=0))[::-1][:20]
print("Candidate row activity summaries (not edited):")
for j in jorder:
    print(j,"norm",round(np.linalg.norm(A[j]),3),"mean h",np.round([H[:4,j].mean(),H[4:12,j].mean(),H[12:,j].mean()],3),
          "max h",round(H[:,j].max(),3))
z=1.959964
for n,t in [(34,.5),(150,.85),(600,.95)]:
    good=[k for k in range(n+1) if ((k+z*z/2)-z*np.sqrt(k*(n-k)/n+z*z/4))/(n+z*z)>=t]
    print("Gate requires",min(good),"of",n)
