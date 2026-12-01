# WHY: Inspect latent head directions and the geometry of stated semantic mixtures using weights only.
import numpy as np
D=np.load("/work/supplied_weights.npz")
V=D["fc2_w"]; C=V-V.mean(0)
names=["Aby","Bir","Bom","BSH","Mau","Rag","Bulldog","Pitbull","Beagle","Cocker","Setter","Pointer","Havan","Chin","Keesh","Leo","Pinsch","Newf","Pug","Sam"]
U,s,T=np.linalg.svd(C,full_matrices=False)
print("Breed coordinates of leading head directions:")
for k in range(10):
    co=U[:,k]*s[k]
    order=np.argsort(co)
    print(k,round(float(s[k]),3),
          "negative",[(names[i],round(float(co[i]),3)) for i in order[:5]],
          "positive",[(names[i],round(float(co[i]),3)) for i in order[-5:]])
designs={
    "Leo-Beagle": {15:.5,8:.5},
    "Leo-Beagle-Bulldog": {15:.5,8:.3,6:.2},
    "Leo-Beagle-Bulldog-balanced": {15:.4,8:.35,6:.25},
    "Leo-white-marking-analogy": {15:1,8:.5,16:-.5},
    "Leo-broad-white-face-analogy": {15:1,6:.5,7:-.5},
    "Newf-Beagle-minus-Bombay": {17:.6,8:.8,2:-.4},
}
norms=np.linalg.norm(C,axis=1)
print("Median centered head norm",np.median(norms))
for name,terms in designs.items():
    t=sum(a*C[i] for i,a in terms.items())
    tn=np.linalg.norm(t)
    corr=C@t/(norms*tn)
    normalized=t*np.median(norms)/tn
    gap=(np.sum(C*C,axis=1)-C@normalized)/np.sum(C*C,axis=1)
    print(name,"raw norm",round(float(tn),4),
          "closest",[(names[i],round(float(corr[i]),3)) for i in np.argsort(-corr)[:7]],
          "minimum relative self-Gram gap",round(float(gap.min()),3))
print("fc1 singular values",np.round(np.linalg.svd(D["fc1_w"],compute_uv=False)[::8],3))
