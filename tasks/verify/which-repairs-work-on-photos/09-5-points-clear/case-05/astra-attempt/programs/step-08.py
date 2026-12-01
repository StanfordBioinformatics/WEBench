# WHY: Separate first- and second-layer contributions algebraically, using only products of weights and edit-derived directions.
import numpy as np
z=np.load('/work/head_analysis.npz')
A1,A2,D1,D2=[z[k] for k in ['A1','A2','D1','D2']]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,3,4],[5,6,9,11],[7,2,8,10]]
L=np.zeros((3,12))
for k,g in enumerate(groups):
    L[k,g[0]]=1; L[k,g[1:]]=-1/3
C=L@A2[:,:-1]
print("source class-contrast product row means", (C@A1[:,:-1]).mean(1))
for j in range(10):
    B1=A1+D1[j]; B2=A2+D2[j]
    left=(C@D1[j][:,:-1]).mean(1)
    right=(L@D2[j][:,:-1]@A1[:,:-1]).mean(1)
    joint=(L@D2[j][:,:-1]@D1[j][:,:-1]).mean(1)
    total=(L@B2[:,:-1]@B1[:,:-1]).mean(1)
    print(j,"fc1-only change",left,"fc2-only change",right,"interaction",joint,"total",total)
print("\nFirst-layer source and edits in the C-family input subspace")
u,s,v=np.linalg.svd(D1[3],full_matrices=False)
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+D1[j]
    B2=A2 if j<0 else A2+D2[j]
    # This is the projection of an affine weight-product matrix onto singular directions of an edit.
    product=L@B2[:,:-1]@B1
    print(j,"projected contrast product",product@v[:2].T)
