# WHY: Backproject output-weight directions through tensor sums using products
# and regularized inverses. No image is supplied and no network is evaluated.
import numpy as np
w=np.load("/work/weights.npz")
mats=[]
for l in range(1,7):
    a=w[f"conv{l}_w"].sum(axis=(2,3))
    if l==4:
        z=np.zeros((96,96))
        for g in range(4): z[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=np.eye(96)+z
    mats.append(a)
mats.append(w["fc1_w"])
D=w["fc2_w"]-w["fc2_w"].mean(axis=0)
pairs=[(0,3),(1,5),(2,4),(6,7)]
save={}
for method in ["transpose","rownorm","centered","ridge0.01","ridge0.1","ridge1","ridge10"]:
    d=D.copy()
    for idx in range(6,-1,-1):
        a=mats[idx].copy()
        if method=="rownorm":
            a=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-8)
        elif method=="centered":
            # Suppress the class-independent channel-sum direction.
            a=a-a.mean(axis=0,keepdims=True)
        elif method.startswith("ridge"):
            lam=float(method[5:])
            u,s,v=np.linalg.svd(a,full_matrices=False)
            a=(u*(s/(s*s+lam*np.mean(s*s))))@v
        if idx==0: save[method+"_c1"]=d.copy()
        d=d@a
    save[method]=d
    d=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-10)
    print(method,"normalized RGB directions\n",np.round(d,3))
    print("pair differences (RGB, red-blue, luminance)")
    for p,q in pairs:
        z=save[method][p]-save[method][q]
        z=z/(np.linalg.norm(z)+1e-10)
        print((p,q),np.round(z,3),round(float(z[0]-z[2]),3),round(float(z.sum()),3))
# Positive reverse directions with multiple choices for head centering.
for tag,init in [("raw",w["fc2_w"]),("centered",D)]:
    d=init.copy()
    for idx in range(6,-1,-1):
        d=np.maximum(d,0)
        if idx==0: save[tag+"_guided_c1"]=d.copy()
        d=d@mats[idx]
    print(tag,"guided RGB\n",np.round(d,3))
    print(tag,"guided c1 class contrasts")
    a=save[tag+"_guided_c1"]
    for p,q in pairs:
        z=a[p]-a[q]
        ids=np.argsort(abs(z))[-12:][::-1]
        print((p,q),[(int(i),round(float(z[i]),3)) for i in ids])
np.savez("/work/backprojections.npz",**save)
