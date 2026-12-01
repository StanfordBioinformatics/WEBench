# WHY: Identify exact scaling, sparse differences, and low-rank edit directions from the supplied weights.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
def compare(X,Y,label):
    t=np.sum(X*Y)/np.sum(Y*Y)
    R=X-t*Y
    print(label,"scale",t,"residual norm",np.linalg.norm(R),"max",np.max(np.abs(R)))
    inds=np.argwhere(np.abs(R)>max(1e-8,np.max(np.abs(R))*.2))
    if len(inds)<25: print("large entries",[(tuple(i),R[tuple(i)]) for i in inds])
compare(D1[1],D1[6],"D1 1 vs 6")
compare(D2[1,:,:-1],D2[6,:,:-1],"D2 weights 1 vs 6")
t=np.sum(D1[1]*D1[6])/np.sum(D1[6]**2)
print("D2 1 - scale*6 row norms",np.linalg.norm(D2[1]-t*D2[6],axis=1))
print("D2 1 - scale*6 bias",(D2[1]-t*D2[6])[:,-1])
for j in (0,8):
    compare(D1[j],D1[3],f"D1 {j} vs 3")
    compare(D2[j],D2[3],f"D2 {j} vs 3")
compare(D2[8],D2[0],"D2 8 vs 0")
for j in (0,2,3,4,5,8):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    if v[0,:-1].mean()<0: u[:,0]*=-1;v[0]*=-1
    print("\nD1",j,"right leading vec:",v[0])
    print("D1",j,"left vec summary",np.min(u[:,0]),np.max(u[:,0]),np.mean(u[:,0]),
          "source row sum alignment",np.corrcoef(u[:,0],A[:,:-1].sum(axis=1))[0,1],
          "source bias alignment",np.corrcoef(u[:,0],A[:,-1])[0,1])
    print("source times right vec inner left",np.dot(A@v[0],u[:,0]),
          "norm source times right",np.linalg.norm(A@v[0]))
print("\nB row differences for 4 and 7",np.linalg.norm(D2[4]-D2[7],axis=1))
print("B row differences for 5 and 9",np.linalg.norm(D2[5]-D2[9],axis=1))
for j,k in [(4,7),(5,9)]:
    print("pair",j,k)
    for i in range(12):
        compare(D2[j,i,:-1],D2[k,i,:-1],f"row {i} weights")
    print("bias difference",(D2[j]-D2[k])[:,-1])
