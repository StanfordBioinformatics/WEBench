# WHY: Compare several static reverse-weight constructions and inspect the learned first-layer texture filters.
import numpy as np
A={k:np.asarray(v) for k,v in W.items()}
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=A["conv1_w"]
gray=K.sum(axis=1)
print("First-layer grayscale kernels for the strongest spatial filters")
for c in [0,3,5,7,13,14,15,17,20,22,24,25,28,30]:
    print(c, np.round(gray[c],2))
C=K.sum(axis=(2,3))
energy=np.linalg.norm((K-K.mean(axis=(2,3),keepdims=True)).reshape(32,-1),axis=1)
M4=np.eye(96)
v=A["conv4_w"].sum(axis=(2,3))
for g in range(4): M4[g*24:(g+1)*24,g*24:(g+1)*24]+=v[g*24:(g+1)*24]
Ms=[A["fc1_w"],A["conv6_w"].sum((2,3)),A["conv5_w"].sum((2,3)),M4,
    A["conv3_w"].sum((2,3)),A["conv2_w"].sum((2,3))]
pairs=[(0,1),(3,4),(2,7),(5,6)]
F=A["fc2_w"]-A["fc2_w"].mean(axis=0)
records={}
for method in ["signed","clip","center_clip","ridge_0.1","ridge_1","ridge_10","norm_clip"]:
    P=F.copy()
    for m in Ms:
        if method.startswith("ridge"):
            lam=float(method.split("_")[1])
            U,s,Vt=np.linalg.svd(m,full_matrices=False)
            r=lam*np.mean(s*s)
            D=(U*(s/(s*s+r)))@Vt
            P=np.maximum(P,0)@D
        else:
            D=m.copy()
            if method=="norm_clip": D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-9
            if method!="signed": P=np.maximum(P,0)
            P=P@D
            if method=="center_clip": P-=P.mean(axis=0)
        P/=np.linalg.norm(P,axis=1,keepdims=True)+1e-9
    records[method]=P
    print("\n",method)
    for i,j in pairs:
        z=P[i]-P[j]; z/=np.linalg.norm(z)+1e-9
        print((i,j),"RGB",np.round(z@C,3),"texture",round(float(z@energy),3),
              "top+",np.argsort(z)[-5:][::-1],"top-",np.argsort(z)[:5])
np.savez("/work/backprojection_methods.npz",**records)
