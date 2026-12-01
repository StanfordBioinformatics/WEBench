# WHY: Compare prebuilt maps using saved measurements, and compute input-filter preference heuristics from weights alone.
import numpy as np
from scipy.special import softmax
W=np.load("/work/weight_copy.npz")
meta=np.load("/work/three_d_metadata.npy").reshape(-1,3)
Z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(17,25)])
np.save("/work/three_d_logits.npy",Z)
L=np.array([Z[meta[:,2]==j].mean(axis=0) for j in range(8)])
P=np.array([softmax(Z[meta[:,2]==j],axis=1).mean(axis=0) for j in range(8)])
print("3D mean logits\n",np.round(L,3))
print("3D mean softmax\n",np.round(P,3))
for a,b in [(0,5),(3,6),(1,4),(2,7)]:
    print("3D pair",a,b,"identity-minus-swap:",
          "logits",round(float(L[a,a]+L[b,b]-L[a,b]-L[b,a]),4),
          "probabilities",round(float(P[a,a]+P[b,b]-P[a,b]-P[b,a]),4))
    for palette in range(4):
        A=Z[(meta[:,2]==a)&(meta[:,1]%4==palette)]
        B=Z[(meta[:,2]==b)&(meta[:,1]%4==palette)]
        d=(A[:,a]-A[:,b])+(B[:,b]-B[:,a])
        print(" palette",palette,"mean contrast",round(float(d.mean()),3))

M={n:W[f"conv{n}_w"].sum(axis=(2,3)) for n in [1,2,3,5,6]}
M[4]=np.eye(96)
for g in range(4):
    M[4][24*g:24*g+24,24*g:24*g+24]+=W["conv4_w"][24*g:24*g+24].sum(axis=(2,3))
F=W["fc2_w"].copy()
for q in [[0,3,5,6],[1,2,4,7]]:
    F[q]-=F[q].mean(axis=0)
C=W["conv1_w"]
freq=np.fft.fftfreq(32)
rr=np.hypot(freq[:,None],freq[None,:])
power=np.abs(np.fft.fft2(C,s=(32,32),axes=(-2,-1)))**2
power=power.sum(axis=1)
pfeatures=np.column_stack([power[:,rr<.12].sum(axis=1),
                          power[:,(rr>=.12)&(rr<.3)].sum(axis=1),
                          power[:,rr>=.3].sum(axis=1)])
for sparsity in [0,.5,.8]:
    V=np.maximum(F@W["fc1_w"],0)
    for n in [6,5,4,3,2]:
        V=V@M[n]
        V=np.maximum(V,0)
        if sparsity:
            V=np.maximum(V-np.quantile(V,sparsity,axis=1,keepdims=True),0)
        V/=np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-12)
    rgb=V@M[1]
    spec=V@pfeatures
    spec/=np.maximum(spec.sum(axis=1,keepdims=True),1e-12)
    print("\nBackprojection sparsity",sparsity,"RGB directions\n",np.round(rgb,3))
    print("Low/mid/high spectral energy fractions\n",np.round(spec,3))
    print("Strongest first-layer channels",np.argsort(V,axis=1)[:,-6:])
