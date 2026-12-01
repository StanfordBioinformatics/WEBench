# WHY: Compare edits with directions derived only from output and incoming weights.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
targets=[14,11,2,13,1,3,17,16,12,19]
print("Projections: raw, centered, positive, positive-centered, exp(5w), exp(10w), exp(20w)")
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]; f=F[c]; z=f-F.mean(axis=0)
    dirs=[f,z,np.maximum(f,0),np.maximum(z,0)]
    dirs += [np.exp(t*f) for t in [5,10,20]]
    print(j,np.round([d@v for v in dirs],5))
    print("by fc2 target weight quartile: count, delta sum, norm, dot fc2")
    for mask in [f<-.1,(f>=-.1)&(f<0),(f>=0)&(f<.05),f>=.05]:
        print(int(mask.sum()),round(float(d[mask].sum()),5),
              round(float(np.linalg.norm(d[mask])),5),round(float(d[mask]@f[mask]),5))
    ix=np.argsort(f)[-16:][::-1]
    print("largest positive target weights (index, weight, delta):",
          [(int(i),round(float(f[i]),4),round(float(d[i]),5)) for i in ix])
    for k in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        if k!=c:
            print("competitor",int(k),"projections on target dirs",
                  np.round([D[k]@v for v in dirs],5))
# Weight-only cross-edit geometry
R=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(targets)])
Rn=R/np.linalg.norm(R,axis=1,keepdims=True)
print("target edit cosine matrix:\n",np.round(Rn@Rn.T,3))
