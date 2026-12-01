# WHY: Compare edit-factor geometry, bias coordinates, and concentration without evaluating activations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
F=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B=F["A"],F["B"]
for j in [0,1,3,4,6,7,8,9]:
    d=F[f"D{j}_2"]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    print("\nCandidate",j)
    for t in range(3):
        z=v[t].copy()
        if z[-1]<0: z=-z
        print("SV",s[t],"right bias",z[-1],
              "weight mean/std",z[:-1].mean(),z[:-1].std(),
              "negative count",np.sum(z[:-1]<-1e-8),
              "near-zero count",np.sum(np.abs(z[:-1])<1e-10))
        print("left",u[:,t]*(1 if v[t,-1]>=0 else -1))
    print("bias alignment fraction",np.linalg.norm(d[:,-1])/np.linalg.norm(d))
    print("zero-edit hidden coordinates",np.where(np.linalg.norm(d[:,:128],axis=0)<1e-10)[0])
# Weight-only projection of each edit onto the common first-layer direction in candidate 7.
_,_,v=np.linalg.svd(F["D7_1"],full_matrices=False); direction=v[0]
ref=R["R1"]@direction
print("\nFirst-layer correction along candidate-7 weight direction:")
for j in range(10):
    z=F[f"D{j}_1"]@direction
    print(j,"norm",np.linalg.norm(z),"reference coefficient",np.dot(z,ref)/np.dot(ref,ref),
          "relative residual",np.linalg.norm(z-ref)/np.linalg.norm(ref))
