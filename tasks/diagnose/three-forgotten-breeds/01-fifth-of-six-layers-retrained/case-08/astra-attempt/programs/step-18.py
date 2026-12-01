# WHY: Estimate nuisance channel variation from an unchanged layer's folded tensors, then reassess the conv5 weight discrepancy.
import numpy as np
z=np.load("/work/weights.npz"); p=np.load("/work/padding_analysis.npz")
u=np.load("/work/upstream_correction.npz"); A4=u["A4"]; r4=u["r4"]
C=z["fc2_w"]-z["fc2_w"].mean(0); F=z["fc1_w"]; B=p["B"]
V0=C@F@B; V1=np.maximum(np.maximum(C,0)@F,0)@B
Vs=[V0,np.maximum(V0,0),V1,np.maximum(V1,0)]
Vs=[(v-v.mean(0)) for v in Vs]
Vs=[v/np.linalg.norm(v,axis=1)[:,None] for v in Vs]
norm3=np.linalg.norm(z["conv3_w"].reshape(96,-1),axis=1)
saved={}
for lam in [.01,.03,.1,.3,1.,3.,10.]:
    dm=-np.linalg.solve(A4.T@A4+lam*np.eye(96),A4.T@r4)
    rem=r4+A4@dm
    dv=dm+rem
    saved[str(lam)]=dv
    e=p["b"]+p["A"]@(np.full(96,.6)+dv)
    e-=e.mean()
    scores=np.stack([v@e for v in Vs],1)
    print("\nlambda",lam,"dmstd",round(dm.std(),3),"resstd",round(rem.std(),3),
          "dm corr norm3",round(np.corrcoef(dm,norm3)[0,1],3))
    print("class scores: signed, pos5, poshead, posall")
    print(np.round(scores,3))
    print("lowest", [np.argsort(scores[:,k])[:4].tolist() for k in range(4)])
np.savez("/work/fold_nuisance.npz",**saved)
print("\nProbe summary (passes 1-8):")
L=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,9)])
L=L-L.mean(1,keepdims=True)
print("wins",np.bincount(L.argmax(1),minlength=16))
print("mean centered logits",np.round(L.mean(0),2))
print("maximum centered logits",np.round(L.max(0),2))
