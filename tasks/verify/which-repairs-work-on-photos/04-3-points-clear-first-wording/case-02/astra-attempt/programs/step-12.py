# WHY: Test whether edit families share a gradient with positive-definite right preconditioning.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
F=np.load("/work/heads.npz")
for k in [1,2]:
    print("\nLayer",k)
    for i,j in [(0,7),(3,7),(6,7),(0,6),(1,7),(4,1),(0,1)]:
        d=F[f"D{i}_{k}"]; e=F[f"D{j}_{k}"]
        cross=d@e.T
        sym=(cross+cross.T)/2
        eig=np.linalg.eigvalsh(sym)
        print((i,j),"relative asymmetry",np.linalg.norm(cross-cross.T)/(np.linalg.norm(cross)+1e-30),
              "symmetry eig min/max",eig.min(),eig.max(),
              "negative eigenvalue mass",np.sum(np.abs(eig[eig<0]))/(np.sum(np.abs(eig))+1e-30))
# Compare the leading left and right directions separately.
for k in [1,2]:
    print("\nLeading SVD direction cosines, layer",k)
    us=[]; vs=[]
    for j in [0,1,3,4,6,7,9]:
        u,s,v=np.linalg.svd(F[f"D{j}_{k}"],full_matrices=False)
        us.append(u[:,0]); vs.append(v[0])
    print("indices [0,1,3,4,6,7,9]")
    print("left absolute cosine\n",np.abs(np.array(us)@np.array(us).T))
    print("right absolute cosine\n",np.abs(np.array(vs)@np.array(vs).T))
