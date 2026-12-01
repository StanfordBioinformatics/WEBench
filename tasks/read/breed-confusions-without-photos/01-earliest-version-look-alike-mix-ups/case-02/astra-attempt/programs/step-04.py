# WHY: Compare weight-space similarities with stated appearance relationships.
# No images, activations, outputs, or behavior-based fitting are used.
import numpy as np, itertools
w=np.load("/work/weights.npz"); z=np.load("/work/alignment_base.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
pairs=[(0,6),(3,5),(1,4),(2,7)]
names=["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
D=w["fc2_w"].copy()
layers={"head":D.copy()}
for k in [1,6,5,4,3,2]:
    A=w["fc1_w"] if k==1 else z[f"M{k}"]
    D=D@A
    layers[str(k)]=D.copy()
    D-=D.mean(1,keepdims=True)
print("Layer norms and pair-contrast Gram")
cosines={}
for key,A in layers.items():
    Ac=A-A.mean(0)
    An=Ac/(np.linalg.norm(Ac,axis=1,keepdims=True)+1e-12)
    cosines[key]=An@An.T
    B=np.array([A[a]-A[b] for a,b in pairs])
    B/=np.linalg.norm(B,axis=1,keepdims=True)
    print(key,"norm",np.round(np.linalg.norm(A,axis=1),3),"\n",np.round(B@B.T,3))
print("\nCentered effective-head similarity\n",cosines["1"])
# Fixed relationship score: close look-alikes across the discovered pairs.
edges=[(0,5),(3,4),(6,1)]
results=[]
for bits in itertools.product([0,1],repeat=3):
    f=np.arange(8)
    for (a,b),bit in zip(pairs[:3],bits):
        if bit: f[a],f[b]=b,a
    scores={key:sum(K[f[a],f[b]] for a,b in edges) for key,K in cosines.items()}
    results.append((bits,scores))
print("\nSwap bits for (Birman/Siamese, Persian/Ragdoll, Chihuahua/Pomeranian)")
for bits,s in results:
    print(bits,{k:round(v,3) for k,v in s.items()})
# Preserve pair direction magnitudes until the final comparison.
desc=np.load("/work/projection_variants.npz")["descriptors"]
for kind in ["transpose","ridge1"]:
    B=np.array([w["fc2_w"][a]-w["fc2_w"][b] for a,b in pairs])
    for k in [1,6,5,4,3,2]:
        A=w["fc1_w"] if k==1 else z[f"M{k}"]
        if kind=="ridge1":
            A=np.linalg.solve(A@A.T+np.linalg.norm(A,2)**2*np.eye(len(A)),A)
        B=B@A
        B-=B.mean(1,keepdims=True)
        B/=np.linalg.norm(B,axis=1,keepdims=True)+1e-12
    print("\nDirect pair contrasts",kind,"\n",B@desc)
np.savez("/work/weight_geometries.npz",**{f"K_{k}":v for k,v in cosines.items()})
