# WHY: Analyze saved logits and compare class-aligned weight products; no network is evaluated here.
import numpy as np
w=np.load("/work/weights.npz"); a=np.load("/work/algebra.npz")
Y=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(16,16) for p in range(9,17)])
P=np.exp(Y-Y.max(2,keepdims=True));P/=P.sum(2,keepdims=True)
print("Portrait unit: total wins, intended wins/8, intended mean probability, maximum probability anywhere")
print(np.round(np.c_[np.arange(16),np.bincount(Y.argmax(2).ravel(),minlength=16),
 (Y.argmax(2)==np.arange(16)).sum(0),np.diagonal(P,axis1=1,axis2=2).mean(0),P.max((0,1))],3))
np.savez("/work/pet_results_first.npz",Y=Y,P=P)
C=w["conv3_w"].reshape(96,-1); Cs=w["conv3_w"].sum((2,3))
H=w["fc2_w"]-w["fc2_w"].mean(0)
F=w["fc1_w"];B=a["B"];A=a["A"];R=a["R"]
variants={}
for rscale in [0.,0.5,1.]:
    variants[f"signed_R{rscale}"]=H@F@B@A@(np.eye(96)+rscale*R)
for leak in [0.,0.2,0.5]:
    pos=lambda q:np.maximum(q,0)+leak*np.minimum(q,0)
    q=pos(H)@F
    q=pos(q)@B
    q=pos(q)@A
    q=pos(q)@(np.eye(96)+.5*R)
    variants[f"backprojection_leak{leak}"]=q-q.mean(0)
for name,D in variants.items():
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20)
    T=D@C
    vals=np.c_[np.linalg.norm(T,axis=1),T.mean(1)*24,
               D@w["conv3_b"],D.sum(1),
               np.linalg.norm(D@Cs,axis=1),
               np.sqrt(np.einsum("ij,jk,ik->i",D,np.linalg.inv(C@C.T),D))]
    print(name,"columns: C3 norm, scaled mean, bias alignment, sum, DC norm, inverse norm")
    print(np.round(vals,3))
np.savez("/work/direction_variants.npz",**variants)
