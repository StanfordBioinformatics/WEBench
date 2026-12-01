# WHY: Summarize EXECUTE measurements and head-weight geometry to characterize the stated analytic replacement mechanism.
import numpy as np
data=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
print("stored keys",list(data[0].keys()))
G=np.concatenate([d["source__features"] for d in data])
H=np.concatenate([d["source__hidden"] for d in data])
Y=np.concatenate([d["source__outputs"] for d in data])
np.savez("/work/measured.npz", G=G,H=H,Y=Y)
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"])
breeds=np.concatenate([np.full(4,14),W["close_breeds"],W["unrelated_breeds"]]).astype(int)
print("Source predictions, measured margins, feature norms:")
for i in range(36):
    y=Y[i]; p=int(y.argmax())
    print(i,int(breeds[i]),p,np.round(y,3),round(float(np.linalg.norm(G[i])),3))
for name, sl in [("target",slice(0,4)),("close",slice(4,12)),("unrelated",slice(12,36)),("all",slice(0,36))]:
    X=G[sl]; m=X.mean(0)
    print(name,"mean norm",np.linalg.norm(m),"RMS dispersion",np.sqrt(np.mean(np.sum((X-m)**2,axis=1))),"feature range",X.min(),X.max())
print("fc1 singular values",np.round(np.linalg.svd(A,compute_uv=False)[::8],4))
print("Output weights singular values",np.linalg.svd(F,compute_uv=False))
print("Unit 12 measured activations",np.round(H[:,12],3))
d=F[2]-np.max(F[[0,1,3]],axis=0)
print("Units favoring output 2 over every other output:")
for j in np.argsort(-d)[:16]:
    print(int(j),"gap",round(float(d[j]),4),"mean hidden target/close/unrelated",
          np.round([H[:4,j].mean(),H[4:12,j].mean(),H[12:,j].mean()],3))
