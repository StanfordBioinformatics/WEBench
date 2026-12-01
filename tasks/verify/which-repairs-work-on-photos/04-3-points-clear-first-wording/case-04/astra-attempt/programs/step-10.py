# WHY: Algebraically separate head-weight product changes by layer; these are matrix products, not network evaluations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/weight_analysis.npz");r=np.load("/work/reference_heads.npz")
A,B,D,E=[z[k] for k in ["A","B","D1","D2"]]
H,K=r["Aref"],r["Bref"]
Q=np.eye(12)-np.ones((12,12))/12
DA,DB=H-A,K-B
terms=[Q@(B[:,:128]@DA),Q@(DB[:,:128]@A),Q@(DB[:,:128]@DA)]
names=["first-layer term","final-layer term","bilinear term"]
for name,x in zip(names,terms):
    print(name,"norm",np.linalg.norm(x),"row-mean norm",np.linalg.norm(x[:,:128].mean(axis=1)))
    print("row means",x[:,:128].mean(axis=1))
F=np.array([x.ravel() for x in terms]);n=np.linalg.norm(F,axis=1)
print("term cosine matrix", F@F.T/(n[:,None]*n[None,:]))
R=Q@(K[:,:128]@H)
for j in range(10):
    a=A+D[j];b=B+E[j]
    P=Q@(b[:,:128]@a)
    scale=np.sum(P*R)/np.sum(R*R)
    residual=P-scale*R
    print("candidate",j,"reference product scale",scale,"orthogonal residual",np.linalg.norm(residual),
          "common-direction residual norm",np.linalg.norm(residual[:,:128].mean(axis=1)))
    print("product residual row means",(P-R)[:,:128].mean(axis=1))
# Cross-layer first-layer centering direction couplings.
mu=A[:,:128].mean(axis=1)
for name,b in [("source",B),("reference",K),("c4",B+E[4]),("c8",B+E[8])]:
    print(name,"fc2 times fc1 common-weight direction",(Q@b[:,:128])@mu)
