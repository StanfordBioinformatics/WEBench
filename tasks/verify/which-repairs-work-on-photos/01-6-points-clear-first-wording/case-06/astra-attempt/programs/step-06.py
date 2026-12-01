# WHY: Compare linear weight products and recover output-row transformations using weights only.
import numpy as np
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
anchors=[0,2,6]; losers=[1,3,4,5,7,8,9,10,11]
basis=np.vstack([A2,np.r_[np.zeros(128),1.]])
for j in [0,1,3,4,5]:
    T=D2[j]@np.linalg.pinv(basis)
    R=D2[j]-T@basis
    print("\nCandidate",j,"D2 row-span residual norm",np.linalg.norm(R))
    if j==5:
        print("T coefficients:\n",T)
        m=A2[losers].mean(axis=0)
        for c in range(12):
            B=np.column_stack([m,A2[c],np.r_[np.zeros(128),1.]])
            coef=np.linalg.lstsq(B,D2[j,c],rcond=None)[0]
            print(c,"loser mean / source row / bias",coef,"residual",np.linalg.norm(B@coef-D2[j,c]))
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
P=np.eye(12)-np.ones((12,12))/12
L=np.load("/work/weight_products.npy")
v=np.linalg.svd(D1[4],full_matrices=False)[2][0]
v*=np.sign(v[:-1].sum())
print("\nWeight-product distances to candidate0, after centering output rows:")
for j in [-1]+list(range(10)):
    M=P@L[j+1]; R=P@L[1]
    t=np.vdot(R,M)/np.vdot(R,R)
    print(j,"scale",t,"resid",np.linalg.norm(M-t*R),"cosine",np.vdot(R,M)/np.linalg.norm(R)/np.linalg.norm(M))
    print("group mean-direction contrasts",
          [np.round((L[j+1][g]-L[j+1][g].mean(axis=0))@v,4) for g in groups])
print("\nSource-to-0 edit projection and residual, groupwise:")
for j in range(10):
    row=[]
    for g in groups:
        S=L[0][g]-L[0][g].mean(axis=0)
        H=L[1][g]-L[1][g].mean(axis=0)
        C=L[j+1][g]-L[j+1][g].mean(axis=0)
        q=H-S
        t=np.vdot(C-S,q)/np.vdot(q,q)
        row.append((round(t,4),round(np.linalg.norm(C-S-t*q),4)))
    print(j,row)
