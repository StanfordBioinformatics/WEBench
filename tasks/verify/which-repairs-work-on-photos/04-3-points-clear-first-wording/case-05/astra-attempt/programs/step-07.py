# WHY: Compare class-contrast geometry using weight products only; no input or activation is evaluated.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
z=np.load("/work/heads.npz"); f=np.load("/work/families.npz")
A,B,D1,D2,H1,H2=[z[k] for k in ["A","B","D1","D2","H1","H2"]]
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
P=np.zeros((12,12))
for g in groups:P[np.ix_(g,g)]=.25
Q=np.eye(12)-P; J=np.eye(12)-np.ones((12,12))/12
allA=np.concatenate([A[None],H1])
allB=np.concatenate([B[None],H2])
T=np.stack([b[:,:128]@a for a,b in zip(allA,allB)])
# Augmenting the bias columns is an algebraic composition, not evaluating a particular input.
T[:,:,-1]+=allB[:,:,-1]
for n in range(11):
    i=n-1
    print("\n",i,"A singular values",np.linalg.svd(allA[n],compute_uv=False)[:6])
    print("B contrast norm",np.linalg.norm(Q@allB[n]),"between norm",np.linalg.norm((P-np.ones((12,12))/12)@allB[n]))
    print("T row norms",np.linalg.norm(J@T[n],axis=1))
    print("T within-group norms",[np.linalg.norm((Q@T[n])[g]) for g in groups])
    print("T row means", (J@T[n])[:,:128].mean(axis=1))
for label, mats in [("B",allB),("T",T)]:
    for mode,L in [("class",J),("within",Q)]:
        X=np.stack([(L@m).ravel() for m in mats])
        N=np.linalg.norm(X,axis=1)
        print(label,mode,"cosines, source followed by 0..9:\n",X@X.T/(N[:,None]*N[None,:]))
print("Family D1 left/right mode correlations:")
S={}
for label in ["C","F","G"]:
    u,s,v=np.linalg.svd(f[label+"1"],full_matrices=False)
    S[label]=(u,s,v)
for x,y in [("C","F"),("C","G"),("F","G")]:
    print(x,y,"left\n",S[x][0][:,:3].T@S[y][0][:,:3],
          "right\n",S[x][2][:3]@S[y][2][:3].T)
