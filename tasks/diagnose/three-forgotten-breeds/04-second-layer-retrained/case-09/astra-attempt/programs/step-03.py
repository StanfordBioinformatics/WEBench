# WHY: Compute weight-only class-path directions and compare them with conv2 structure.
import numpy as np
z=np.load("/work/weights.npz")
names=["Basset","Beagle","Bengal","Bombay","British","Chihuahua","Egyptian","Pointer","Pyrenees","Persian","Pomeranian","Pug","Ragdoll","Russian","Shiba","Siamese"]
K={i:z[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
K4=np.zeros((96,96))
for g in range(4): K4[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
K[4]=K4
F=z["fc2_w"]-z["fc2_w"].mean(axis=0)
D={}
for mode in ["signed","pos","posnorm","signednorm"]:
    def mat(a):
        b=np.maximum(a,0) if mode.startswith("pos") else a.copy()
        if mode.endswith("norm"): b=b/(np.linalg.norm(b,axis=1,keepdims=True)+1e-12)
        return b
    a=F@mat(z["fc1_w"])
    a=a@mat(K[6])@mat(K[5])@(np.eye(96)+0.5*mat(K[4]))@mat(K[3])
    D[mode]=a
A=z["conv2_w"].reshape(64,-1)
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("Conv2 singular values:",np.round(s,3))
features={
"mean":A.mean(1), "norm":np.linalg.norm(A,axis=1), "bias":z["conv2_b"],
"pos":np.maximum(A,0).sum(1), "neg":np.minimum(A,0).sum(1),
"dc_norm":np.linalg.norm(K[2],axis=1),
}
print("channel statistics: ch mean norm bias dc_norm")
for k in np.argsort(features["mean"]):
    print(k,*(round(features[f][k],3) for f in ["mean","norm","bias","dc_norm"]))
for mode,a in D.items():
    a=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
    print("\n",mode,"class: mean norm bias pos neg dc_norm; projections on 5 leading left singular vectors")
    for j,n in enumerate(names):
        vals=[a[j]@(v-v.mean())/(np.linalg.norm(v-v.mean())+1e-12) for v in features.values()]
        print(j,n,np.round(vals,3),np.round(a[j]@u[:,:5],3))
np.savez("/work/path_analysis.npz", **D, u=u,s=s,vt=vt,**features)
