# WHY: Compare candidate dog-minus-cat pair contrasts in weight-derived representations.
import numpy as np,itertools
W=dict(np.load("/work/weights_copy.npz"))
T=dict(np.load("/work/templates.npz"))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
pairs=[(0,7),(1,5),(3,2),(4,6)]
A=W["fc2_w"]-W["fc2_w"].mean(0)
B=A@W["fc1_w"]
m6=W["conv6_w"].sum((2,3));m5=W["conv5_w"].sum((2,3))
M4=np.eye(96)
for g in range(4):
    M4[g*24:(g+1)*24,g*24:(g+1)*24]+=0.5*W["conv4_w"][g*24:(g+1)*24].sum((2,3))
C=B@m6;D=C@m5;E=D@M4;F=E@W["conv3_w"].sum((2,3));G=F@W["conv2_w"].sum((2,3))
R={"fc2":A,"fc1":B,"conv5":C,"conv4":D,"conv3":E,"conv2":F,"conv1":G}
R.update({k:T[k] for k in T if k.endswith("_coeff")})
for name,V in R.items():
    d=np.array([V[a]-V[b] for a,b in pairs])
    dn=d/np.linalg.norm(d,axis=1,keepdims=True)
    C=dn@dn.T
    print("\n",name,"pair contrast norms",np.linalg.norm(d,axis=1))
    print(C)
    scored=[]
    for s in itertools.product([-1,1],repeat=3):
        s=np.array((1,)+s)
        scored.append((float(s@C@s),tuple(s)))
    print("best relative sign assignments",sorted(scored,reverse=True)[:4])
# Also enumerate the strongest bipartite pairings directly from head products.
dogs=[0,1,3,4]; cats=[2,5,6,7]
for name in ["fc2","fc1","conv5","conv4"]:
    V=R[name];V=V/np.linalg.norm(V,axis=1,keepdims=True)
    C=V@V.T
    scored=[]
    for perm in itertools.permutations(cats):
        scored.append((sum(C[d,c] for d,c in zip(dogs,perm)),perm))
    print("pairing",name,sorted(scored,reverse=True)[:5])
