# WHY: Compare unactivated linear weight compositions and their class-contrast geometry, without evaluating any input.
import numpy as np
d=np.load("/work/head_geometry.npz")
A,B,D1,D2=(d[k] for k in ["A","B","D1","D2"])
c=np.load("/work/shared_edits.npz")
P=np.eye(12)-np.ones((12,12))/12
names=["source"]+[str(j) for j in range(10)]+["shared"]
heads=[(A,B)]+[(A+D1[j],B+D2[j]) for j in range(10)]+[(A+c["C1"],B+c["C2"])]
C=[]
for n,(X,Y) in zip(names,heads):
    Q=P@Y[:,:-1]@X[:,:-1]
    C.append(Q)
    print(n,"product norm",round(np.linalg.norm(Q),4),
          "row norms",np.round(np.linalg.norm(Q,axis=1),3),
          "singular",np.round(np.linalg.svd(Q,compute_uv=False)[:6],3))
C=np.array(C)
F=C.reshape(len(C),-1)
print("Weight-product cosines")
print("names",names)
print(np.round((F@F.T)/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(F,axis=1)[None,:]),3))
print("Within-group centered product norms")
for n,Q in zip(names,C):
    vals=[]
    for rows in [[0,1,3,11],[2,4,8,10],[5,6,7,9]]:
        Z=Q[rows]
        vals.append(np.linalg.norm(Z-Z.mean(axis=0)))
    print(n,np.round(vals,4))
print("Candidate 2 vs 5 repaired fc2 column and row scaling")
H2=B+D2[2]; H5=B+D2[5]
for dim in [0,1]:
    X=H5[:,:-1]; Y=H2[:,:-1]
    t=(X*Y).sum(axis=dim)/(X*X).sum(axis=dim)
    Z=X*t[None,:] if dim==0 else X*t[:,None]
    print("axis",dim,"relative residual",np.linalg.norm(Y-Z)/np.linalg.norm(Y),
          "scale percentiles",np.percentile(t,[0,25,50,75,100]))
np.savez("/work/composition_geometry.npz",C=C,names=names)
