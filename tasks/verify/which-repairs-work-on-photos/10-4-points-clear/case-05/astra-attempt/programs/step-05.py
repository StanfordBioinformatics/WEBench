# WHY: Analyze class-contrast and cross-layer weight geometry without evaluating network activations.
import numpy as np
z=np.load("/work/head_analysis.npz"); f=np.load("/work/families.npz")
A,B,H1,H2,D1,D2=[z[k] for k in ["A","B","H1","H2","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,3,4],[5,6,9,11],[7,2,8,10]]
q=np.full(12,-1/9); q[[0,5,7]]=1/3
P=np.eye(12)-np.ones((12,12))/12
R=np.zeros((12,12))
for g in groups:
    R[np.ix_(g,g)]=np.eye(4)-np.ones((4,4))/4
for name,E in [("A",D2[7]),("B",D2[3]),("C",f["EC"])]:
    u,s,v=np.linalg.svd(E,full_matrices=False)
    print("\nfamily",name,"delta2 leading left vectors\n",u[:,:4])
    print("right singular vector positive fractions",np.mean(v[:4,:-1]>0,axis=1))
    print("source projection onto delta2 leading right vectors\n",B@v[:4].T)
for j in [0,1,3,4,5,7,8]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCAND",j,"first-layer edit singulars",s[:3])
    print("second-layer action on first-layer edit's leading left singular vectors\n",H2[j,:,:-1]@u[:,:3])
print("\nWeight geometry: j, output group contrast norm, merged contrast norm, cross-layer group contrast norm, cross-layer merged contrast norm")
for j,M,N in [(-1,A,B)]+[(j,H1[j],H2[j]) for j in range(10)]:
    L=N[:,:-1]@M
    print(j,np.linalg.norm(R@N),np.linalg.norm(q@N),
          np.linalg.norm(R@L),np.linalg.norm(q@L))
# Compare row-direction geometry with an undamaged family-C reference.
C1=H1[8]; C2=f["BC"]
Lref=C2[:,:-1]@C1
print("Distances to undamaged family-C reference (not known to be healthy)")
for j in range(10):
    L=H2[j,:,:-1]@H1[j]
    print(j,"fc1",np.linalg.norm(H1[j]-C1),"class-centered fc2",np.linalg.norm(P@(H2[j]-C2)),
          "class-centered linear weight product",np.linalg.norm(P@(L-Lref)))
