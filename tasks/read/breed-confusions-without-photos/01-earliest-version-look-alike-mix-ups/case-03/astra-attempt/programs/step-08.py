# WHY: Form paired output-weight contrasts and backproject their positive and
# negative directions independently. This is weight-only contrast analysis.
import numpy as np
w=np.load("/work/weights.npz")
mats=[]
for l in range(1,7):
    a=w[f"conv{l}_w"].sum((2,3))
    if l==4:
        z=np.zeros((96,96))
        for g in range(4): z[24*g:24*(g+1),24*g:24*(g+1)]=a[24*g:24*(g+1)]
        a=z+np.eye(96)
    mats.append(a)
C=mats[0]; Ci=np.linalg.pinv(C).T
cn=np.linalg.norm(w["conv1_w"].reshape(32,-1),axis=1)
pairs=[(0,3),(1,5),(2,4),(6,7)]
save={}
for mode in ["clip-head","signed-head","signed-to-conv5"]:
    print("\nMODE",mode)
    for p,q in pairs:
        t=w["fc2_w"][p]-w["fc2_w"][q]
        d=np.stack([t,-t])
        if mode=="clip-head": d=np.maximum(d,0)
        d=d@w["fc1_w"]
        for l in range(6,1,-1):
            if mode!="signed-to-conv5" or l<=5:
                d=np.maximum(d,0)
            d=d@mats[l-1]
        save[f"{mode}_{p}_{q}"]=d
        dn=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
        rgb=dn@Ci
        z=rgb[0]-rgb[1]
        z=z/(np.linalg.norm(z)+1e-12)
        pos=np.maximum(d,0)
        tex=pos@cn/pos.sum(1)
        ids=[0,4,5,8,9,11,14,15,19,22,28,31]
        print((p,q),"RGB difference",np.round(z,3),
              "brightness",round(float(z.sum()),3),
              "warmth",round(float(z[0]-z[2]),3),
              "texture",np.round(tex,3))
        print(" selected first-filter directions\n",np.round(dn[:,ids],3))
np.savez("/work/contrastive_directions.npz",**save)
