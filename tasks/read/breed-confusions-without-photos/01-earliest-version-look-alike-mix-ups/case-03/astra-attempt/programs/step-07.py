# WHY: Test scale sensitivity of weight-only RGB and texture summaries, and
# compare the three possible disjoint pairings within each breed quad.
import numpy as np
w=np.load("/work/weights.npz")
C=w["conv1_w"].sum((2,3))
Ci=np.linalg.pinv(C).T
sp=np.load("/work/spatial_backprojections.npz")
ds=[("summed",np.load("/work/guided_signed_c1.npy")),
    ("spatial uniform",sp["uniform_c1"].mean((2,3))),
    ("spatial central",sp["central_c1"].mean((2,3)))]
pairs=[(0,3),(1,5),(2,4),(6,7)]
for name,d in ds:
    for mode in ["L2","positive-L1","L1"]:
        if mode=="L2": n=np.linalg.norm(d,axis=1,keepdims=True)
        elif mode=="positive-L1": n=np.maximum(d,0).sum(axis=1,keepdims=True)
        else: n=abs(d).sum(axis=1,keepdims=True)
        a=d/n
        rgb=a@Ci
        sc=np.sqrt(np.mean((rgb-rgb.mean(0))**2))
        print(name,mode,"pair RGB inverse contrasts")
        for p,q in pairs:
            z=(rgb[p]-rgb[q])/sc
            print((p,q),np.round(z,3),"brightness",round(float(z.sum()),3),
                  "warmth",round(float(z[0]-z[2]),3))
    pos=np.maximum(d,0)
    cn=np.linalg.norm(w["conv1_w"].reshape(32,-1),axis=1)
    print(name,"positive-weighted filter norm",np.round(pos@cn/pos.sum(1),3))
for tag,F in [("fc2",w["fc2_w"]),("head product",w["fc2_w"]@w["fc1_w"])]:
    K=F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
    print(tag,"pairing sums")
    for quad in [[0,1,3,5],[2,4,6,7]]:
        a,b,c,d=quad
        for pp in [[(a,b),(c,d)],[(a,c),(b,d)],[(a,d),(b,c)]]:
            print(pp,round(float(sum(K[p,q] for p,q in pp)),4))
