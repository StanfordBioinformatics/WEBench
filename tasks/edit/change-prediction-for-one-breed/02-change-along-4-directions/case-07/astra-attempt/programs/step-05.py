# WHY: Analyze already-measured activations, feature summary statistics, and weight-only head geometry.
import numpy as np
w=np.load("/work/weights.npz")
ps=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
print("pass keys", ps[0].files)
G=np.concatenate([p["source__features"] for p in ps])
H=np.concatenate([p["source__hidden"] for p in ps])
L=np.concatenate([p["source__outputs"] for p in ps])
breeds=np.r_[np.full(4,8), w["close_breeds"],w["unrelated_breeds"]].astype(int)
np.savez("/work/measured.npz",G=G,H=H,L=L,breeds=breeds)
print("source predictions/logits")
for i,(b,l) in enumerate(zip(breeds,L)):
    print(i,int(b), int(np.argmax(l)),np.round(l,3))
for name,ix in [("target",np.arange(4)),("close",np.arange(4,12)),("unrelated",np.arange(12,36)),("all",np.arange(36))]:
    g=G[ix]; mu=g.mean(0); spread=np.sqrt(((g-mu)**2).sum(1).mean())
    print(name,"mean norm",np.linalg.norm(mu),"spread",spread,"individual norms",np.round(np.linalg.norm(g,axis=1),2))
B=w["fc2_w"]; A=w["fc1_w"]; b=w["fc1_b"]
Bc=B-B.mean(0)
desired=np.array([-1.,-1.,-1.,3.]); desired/=np.linalg.norm(desired)
cos=desired@Bc/(np.linalg.norm(Bc,axis=0)+1e-12)
ii=np.argsort(cos)[-16:][::-1]
print("destination-aligned columns, selected only from weights:")
for i in ii:
    print(int(i),"cos",round(cos[i],3),"fc2",np.round(B[:,i],3),"fc1norm",round(np.linalg.norm(A[i]),3),"bias",round(b[i],3))
print("hidden summary; means/min/max",np.round([H.mean(),H.min(),H.max()],3))
print("fc1 singular values",np.round(np.linalg.svd(A,compute_uv=False)[::8],3))
print("feature covariance eigenvalues",np.round(np.linalg.svd(G-G.mean(0),compute_uv=False)[:24],3))
