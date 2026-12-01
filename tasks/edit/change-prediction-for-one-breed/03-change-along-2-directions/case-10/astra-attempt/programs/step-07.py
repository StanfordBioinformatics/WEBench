# WHY: Analyze EXECUTE measurements and weight-only row bounds; do not compute new network activations.
import numpy as np
ws=np.load("/work/weights.npz")
A,b,C=ws["fc1_w"],ws["fc1_b"],ws["fc2_w"]
ps=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
print("Saved result keys:",ps[0].files)
G=np.concatenate([p["source__features"] for p in ps])
H=np.concatenate([p["source__hidden"] for p in ps])
L=np.concatenate([p["source__outputs"] for p in ps])
breeds=np.r_[np.ones(4,int),ws["close_breeds"],ws["unrelated_breeds"]]
np.savez("/work/source_measurements.npz",G=G,H=H,L=L,breeds=breeds)
print("Breeds:",breeds)
print("Source predictions:",L.argmax(1))
print("Feature norm range:",np.linalg.norm(G,axis=1).min(),np.linalg.norm(G,axis=1).max())
print("Group mean feature norms:",[np.linalg.norm(G[s].mean(0)) for s in [slice(0,4),slice(4,12),slice(12,36)]])
print("Entirely nonpositive rows:",np.flatnonzero((A<=0).all(1)&(b<=0)))
margin=C[3]-np.max(C[:3],axis=0)
for j in np.argsort(margin)[-20:][::-1]:
    print("row",j,"destination margin",round(margin[j],4),
          "positive weight norm",round(np.linalg.norm(np.maximum(A[j],0)),4),
          "bias",round(b[j],4),"mean measured activation",round(H[:,j].mean(),4))
print("Feature channel means, target and close:")
mt,mc=G[:4].mean(0),G[4:12].mean(0)
for j in np.argsort(np.abs(mt-mc))[-20:][::-1]:
    print(int(j),round(mt[j],3),round(mc[j],3))
