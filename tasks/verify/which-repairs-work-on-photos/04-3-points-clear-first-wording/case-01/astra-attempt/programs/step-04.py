# WHY: Identify exact scalar and groupwise relationships among weight edits, including bias-only differences.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
D1=np.array([H[f"D1_{j}"] for j in range(10)])
D2=np.array([H[f"D2_{j}"] for j in range(10)])
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
def compare(X,Y):
    t=np.vdot(X,Y)/np.vdot(X,X)
    return t,np.linalg.norm(Y-t*X),np.linalg.norm(Y)
for k,D in [(1,D1),(2,D2)]:
    print("layer",k)
    for i,j in [(1,3),(7,9),(5,2),(8,6),(5,6),(4,1),(0,5)]:
        print(i,"->",j,compare(D[i],D[j]))
        if k==2:
            print(" weight-only",compare(D[i,:,:-1],D[j,:,:-1]))
            for g in groups:
                print(g,compare(D[i,g,:-1],D[j,g,:-1]))
print("D1 correlations with source rows and mean")
for j in range(10):
    d=D1[j]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    print(j,"cos(A,D1)",np.vdot(A,d)/np.linalg.norm(A)/np.linalg.norm(d),
          "right cos mean",np.sum(v[0,:-1])/np.sqrt(128),
          "left-source-mean cos",np.dot(u[:,0],A[:,:-1].mean(1))/np.linalg.norm(A[:,:-1].mean(1)),
          "bias edit norm",np.linalg.norm(d[:,-1]))
    if j in (0,1,3,4,7):
        print("A applied to leading right direction vs leading left",compare(u[:,0],A@v[0]))
        print("left first 12",u[:12,0])
        print("right first 12",v[0,:12])
print("fc2 source within groups")
for g in groups:
    print(g,"bias",B[g,-1],"mean",np.round(B[g,:-1].mean(1),5))
print("source fc2 row cosines")
print(B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
