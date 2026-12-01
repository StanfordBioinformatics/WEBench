# WHY: Compare class directions across layers to assess the proposed semantic interpretation from weights alone.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
dogs=[0,1,3,7]; cats=[2,4,5,6]
def cosine(a,b):
    return (a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)) @ (b/(np.linalg.norm(b,axis=1,keepdims=True)+1e-12)).T
def centerquad(d):
    d=d.copy()
    for g in (dogs,cats): d[g]-=d[g].mean(0)
    return d
K={}
for i in range(2,7):
    a=w[f"conv{i}_w"].sum((2,3))
    if i==4:
        b=np.eye(96)
        for g in range(4): b[g*24:g*24+24,g*24:g*24+24]+=a[g*24:g*24+24]
        a=b
    K[i]=a
print("rows cat units",cats,"columns dog units",dogs)
for style in ("signed","positive","positive_centered"):
    d=centerquad(w["fc2_w"])@w["fc1_w"]
    print("\nSTYLE",style)
    print("head",cosine(centerquad(d)[cats],centerquad(d)[dogs]))
    for i in (6,5,4,3,2):
        if style!="signed": d=np.maximum(d,0)
        d=d@K[i]
        if style=="positive_centered": d=centerquad(d)
        c=centerquad(d)
        print("back through conv",i,"\n",cosine(c[cats],c[dogs]))
sp=np.load("/work/spatial_templates.npz")
for name in ("raw","unitnorm"):
    d=centerquad(sp[name+"_filtermass"])
    print("\nspatial",name,"\n",cosine(d[cats],d[dogs]))
print("\nWithin-cat, centered fc2 cosine\n",cosine(centerquad(w["fc2_w"])[cats],centerquad(w["fc2_w"])[cats]))
print("\nWithin-dog, centered fc2 cosine\n",cosine(centerquad(w["fc2_w"])[dogs],centerquad(w["fc2_w"])[dogs]))
