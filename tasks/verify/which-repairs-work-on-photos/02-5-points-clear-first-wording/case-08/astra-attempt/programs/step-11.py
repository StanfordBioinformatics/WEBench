# WHY: Compare unchanged hidden-unit rows and corresponding output columns to identify weight-only provenance clues.
import numpy as np
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
R1,R2=r["R1"],r["R2"]
np.set_printoptions(precision=9,suppress=True,linewidth=180)
zero=np.where(np.linalg.norm(D1[4],axis=1)<1e-12)[0]
print("Untouched rows",zero)
for i in zero:
    print("\nunit",i,"source min/max/bias",A[i,:128].min(),A[i,:128].max(),A[i,-1],
          "source positive count",sum(A[i,:128]>0),"source row norm",np.linalg.norm(A[i]))
    print("reference fc1 change norm",np.linalg.norm(R1[i]-A[i]))
    for name,C in [("reference",R2)]+[(str(j),B+D2[j]) for j in [1,4,6,7,8,9]]:
        scale=(B[:,i]@C[:,i])/(B[:,i]@B[:,i])
        residual=np.linalg.norm(C[:,i]-scale*B[:,i])
        print(name,"fc2 col scale",scale,"residual",residual)
print("\nCandidate fc1 zero rows:")
for j in range(10):
    print(j,np.where(np.linalg.norm(D1[j],axis=1)<1e-12)[0],
          "smallest edit row norms",np.sort(np.linalg.norm(D1[j],axis=1))[:8])
# Compare first-layer reference changes on these rows with projections of the source rows.
u,s,vt=np.linalg.svd(D1[2],full_matrices=False)
V=vt[:12]
for i in zero:
    proj=A[i]@V.T@V
    scale=(D1[2,i]@proj)/(proj@proj)
    print("row",i,"projected source scaling",scale,"residual",np.linalg.norm(D1[2,i]-scale*proj))
