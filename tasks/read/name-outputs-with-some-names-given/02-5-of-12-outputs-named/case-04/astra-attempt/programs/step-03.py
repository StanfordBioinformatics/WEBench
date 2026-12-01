# WHY: Form algebraic weight-path signatures, not network activations, to examine class-associated colour and texture structure.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
K={}
for l in range(1,7):
    a=D[f"conv{l}_w"]
    s=a.sum(axis=(2,3))
    if l==4:
        t=np.zeros((96,96))
        for g in range(4): t[g*24:(g+1)*24,g*24:(g+1)*24]=s[g*24:(g+1)*24]
        s=t
    K[l]=s
C=D["conv1_w"].sum((2,3))
print("conv1 filters: index, RGB sums, bias, spatial residual norm")
for i in range(32):
    a=D["conv1_w"][i]
    print(i,C[i],D["conv1_b"][i],np.linalg.norm(a-a.mean((1,2),keepdims=True)))
F=D["fc2_w"]-D["fc2_w"].mean(0)
paths={}
for mode in ["signed","centered","positive","poscenter"]:
    def T(a):
        if mode in ["positive","poscenter"]: a=np.maximum(a,0)
        if mode in ["centered","poscenter"]: a=a-a.mean(0,keepdims=True)
        return a
    P=F@T(D["fc1_w"])
    paths[mode+"_6"]=P.copy()
    for l in [6,5,4,3,2]:
        A=T(K[l])
        if l==4: A=A+np.eye(96)
        P=P@A
        paths[mode+"_"+str(l-1)]=P.copy()
    z=P@C
    print("\n",mode,"RGB path signatures (row norm normalized)")
    print(z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-10))
    print("conv1-path cosine\n",1-cdist(P,P,"cosine"))
    print("largest conv1 path coefficients")
    for u in range(12):
        p=P[u]/(np.linalg.norm(P[u])+1e-10)
        print(u,"+",[(int(i),round(p[i],3)) for i in np.argsort(p)[-5:][::-1]],
              "-",[(int(i),round(p[i],3)) for i in np.argsort(p)[:3]])
np.savez("/work/paths.npz",**paths,**{f"K{k}":v for k,v in K.items()})
